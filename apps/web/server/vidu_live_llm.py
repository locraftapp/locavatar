"""Session-scoped access to a Chat Completions endpoint."""

import asyncio
import ipaddress
import json
import re
import socket
from dataclasses import dataclass, field

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, ThreadedResolver
from aiohttp.helpers import is_ip_address
from yarl import URL


RESPONSE_LIMIT = 65536
# Hosted reasoning models answer in seconds even with thinking off, so the budget is generous; a reply that
# overruns it falls back to a built-in line, which plays from the pre-rendered cache straight away.
DIALOGUE_TIMEOUT = ClientTimeout(total=20, sock_connect=5)
# A finished sentence of at least four characters: CJK or !/? terminators, or a period once the next token shows it isn't a decimal point.
SENTENCE = re.compile(r"\S.{3,}?(?:[。！？!?]|\.(?=\s))")
# Reasoning that models emit as ordinary content: a <think> block, or an aside the reply opens with.
THINK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
THINK_OPEN = re.compile(r"<(think|thinking|reasoning)>", re.IGNORECASE)
ASIDE = {"（": "）", "(": ")", "【": "】", "[": "]", "《": "》"}
CLOSED_ASIDE = re.compile(r"^\s*(?:（[^（）]*）|\([^()]*\)|【[^【】]*】|\[[^\[\]]*\]|《[^《》]*》)")
# Providers whose models reason by default need it switched off, or a short max_tokens returns only thinking.
# Unknown fields are ignored by most Chat Completions servers; a 400 retries without them.
THINKING_OFF = {
    "thinking": {"type": "disabled"},                    # DeepSeek
    "enable_thinking": False,                            # Qwen, DashScope
    "chat_template_kwargs": {"enable_thinking": False},  # vLLM, SGLang
    "reasoning": {"enabled": False},                     # OpenRouter
}


class DialogueError(Exception):
    pass


def spoken(text):
    """Drop reasoning a model wrote as content; None while an unterminated block may still be reasoning."""
    text = THINK.sub("", text)
    if THINK_OPEN.search(text):
        return None
    while True:
        stripped = CLOSED_ASIDE.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped
    text = " ".join(text.split())
    # An aside that has not closed yet would otherwise look like a finished sentence.
    return None if text[:1] in ASIDE else text


async def first_sentence(content):
    """Read a streamed Chat Completions response only until its first complete spoken sentence."""
    received, parts, finish = 0, [], None
    async for line in content:
        received += len(line)
        if received > RESPONSE_LIMIT:
            raise DialogueError("LLM 响应超过 64 KiB。")
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if not chunk.get("choices"):
            continue
        choice = chunk["choices"][0]
        delta = choice.get("delta") or {}
        # Reasoning returned in its own field is never spoken.
        if isinstance(delta.get("content"), str):
            parts.append(delta["content"])
        finish = choice.get("finish_reason") or finish
        text = spoken("".join(parts))
        sentence = SENTENCE.match(text) if text else None
        if sentence:
            return sentence[0], "stop"
    # A stream that ended mid-aside produced only reasoning; an empty answer falls back to a built-in reply.
    return spoken("".join(parts)) or "", finish


def public_address(host):
    address = ipaddress.ip_address(host)
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped:
            address = address.ipv4_mapped
        elif address.sixtofour or address.teredo or address.scope_id:
            return False
    return address.is_global and not address.is_multicast and not address.is_reserved


class PublicResolver(ThreadedResolver):
    async def resolve(self, host, port=0, family=socket.AF_UNSPEC):
        addresses = await super().resolve(host, port, family)
        if not addresses or any(not public_address(address["host"]) for address in addresses):
            raise DialogueError("接口解析到非公网地址，请在服务端配置允许的 LLM 来源。")
        return addresses


@dataclass(frozen=True)
class DialogueConfig:
    url: URL
    model: str
    api_key: str = field(repr=False)
    trusted: bool

    @classmethod
    def parse(cls, payload, allowed_origins):
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise DialogueError("无效的 LLM 配置。")
        endpoint, model, api_key = (payload.get(name, "") for name in ("endpoint", "model", "api_key"))
        if not all(isinstance(value, str) for value in (endpoint, model, api_key)):
            raise DialogueError("无效的 LLM 配置。")
        endpoint, model, api_key = endpoint.strip(), model.strip(), api_key.strip()
        if not endpoint or not model or len(endpoint) > 1024 or len(model) > 256:
            raise DialogueError("请填写接口地址和模型 ID。")
        if len(api_key) > 2048 or (api_key and not re.fullmatch(r"[!-~]+", api_key)):
            raise DialogueError("API Key 格式无效。")
        try:
            url = URL(endpoint)
            if url.scheme not in ("http", "https") or not url.host or url.user is not None or url.query_string or url.fragment:
                raise ValueError
            trusted = url.origin() in allowed_origins
        except ValueError as error:
            raise DialogueError("请输入 HTTP(S) 接口地址，API Key 请单独填写。") from error
        if not trusted:
            if url.scheme != "https":
                raise DialogueError("公网 LLM 接口须使用 HTTPS。")
            try:
                valid = public_address(url.raw_host)
            except ValueError:
                valid = not is_ip_address(url.raw_host) and bool(re.fullmatch(r"[a-zA-Z0-9.-]+", url.raw_host))
            if not valid:
                raise DialogueError("内网 LLM 接口须在服务端配置允许的来源。")
        path = url.path.rstrip("/")
        if not path.endswith("/chat/completions"):
            path += "/chat/completions" if path else "/v1/chat/completions"
        return cls(url.with_path(path), model, api_key, trusted)

    async def complete(self, messages, max_tokens=60):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                **THINKING_OFF}
        resolver = None if self.trusted else PublicResolver()
        try:
            connector = TCPConnector(resolver=resolver, use_dns_cache=False)
            async with ClientSession(connector=connector, timeout=DIALOGUE_TIMEOUT, trust_env=False) as client:
                async with client.post(self.url, json=body, headers=headers, allow_redirects=False) as response:
                    if response.status == 400:
                        # A server that rejects the thinking switches gets the plain request instead.
                        await response.release()
                        body = {key: value for key, value in body.items() if key not in THINKING_OFF}
                        response = await client.post(self.url, json=body, headers=headers, allow_redirects=False)
                    async with response:
                        return await self.read(response)
        except asyncio.TimeoutError as error:
            raise DialogueError("LLM 接口超时。") from error
        except (ClientError, OSError) as error:
            raise DialogueError("无法连接 LLM 接口，请检查地址和证书。") from error
        finally:
            if resolver is not None:
                await resolver.close()

    async def read(self, response):
        try:
            if response.status != 200:
                raise DialogueError(f"LLM 接口返回 HTTP {response.status}。")
            if response.content_type == "text/event-stream":
                text, finish = await first_sentence(response.content)
            else:
                try:
                    await response.content.readexactly(RESPONSE_LIMIT + 1)
                except asyncio.IncompleteReadError as result:
                    payload = json.loads(result.partial)
                else:
                    raise DialogueError("LLM 响应超过 64 KiB。")
                choice = payload["choices"][0]
                text, finish = spoken(choice["message"]["content"] or ""), choice.get("finish_reason")
            answer = " ".join(text.split()).strip(' "“”') if isinstance(text, str) else ""
            if finish == "length" or len(answer) > 90:
                answer = re.match(r".{0,89}[。！？.!?]", answer[:90])
                answer = answer[0] if answer else ""
            if not answer:
                raise DialogueError("LLM 接口没有返回可朗读的文本，请检查模型和接口。")
            return answer
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise DialogueError("LLM 响应格式无效，请使用兼容 Chat Completions 的接口。") from error
