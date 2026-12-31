use futures_util::StreamExt;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const RESPONSE_LIMIT: usize = 65536;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DialogueConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key: String,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

pub fn normalize_completions_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{}/chat/completions", trimmed)
    } else {
        format!("{}/v1/chat/completions", trimmed)
    }
}

pub fn clean_spoken_text(raw: &str) -> Option<String> {
    static RE_THINK: OnceLock<Regex> = OnceLock::new();
    static RE_UNCLOSED: OnceLock<Regex> = OnceLock::new();
    static RE_ASIDE: OnceLock<Regex> = OnceLock::new();

    // Note: Rust's `regex` crate intentionally does not support backreferences (`\1`),
    // so each tag pair must be enumerated explicitly.
    let re_think = RE_THINK.get_or_init(|| {
        Regex::new(r"(?is)<think>.*?</think>|<thinking>.*?</thinking>|<reasoning>.*?</reasoning>")
            .expect("valid think-block regex")
    });
    let re_unclosed = RE_UNCLOSED.get_or_init(|| {
        Regex::new(r"(?is)<(think|thinking|reasoning)>").expect("valid unclosed-think regex")
    });
    let re_aside = RE_ASIDE.get_or_init(|| {
        Regex::new(r"^\s*(?:（[^（）]*）|\([^()]*\)|【[^【】]*】|\[[^\[\]]*\]|《[^《》]*》)")
            .expect("valid aside regex")
    });

    let stripped = re_think.replace_all(raw, "");
    if re_unclosed.is_match(&stripped) {
        return None;
    }

    let mut cur = stripped.into_owned();
    loop {
        let next = re_aside.replace(&cur, "").into_owned();
        if next == cur {
            break;
        }
        cur = next;
    }

    let collapsed = cur.split_whitespace().collect::<Vec<_>>().join(" ");
    let first = collapsed.chars().next();
    if matches!(first, Some('（' | '(' | '【' | '[' | '《')) {
        return None;
    }
    Some(collapsed)
}

fn first_sentence_match(text: &str) -> Option<String> {
    static RE_SENTENCE: OnceLock<Regex> = OnceLock::new();
    let re = RE_SENTENCE.get_or_init(|| {
        Regex::new(r"\S.{3,}?(?:[。！？!?]|\.(?:\s|$))").expect("valid sentence regex")
    });
    re.find(text).map(|m| m.as_str().trim().to_string())
}

pub async fn compose_reply(
    cfg: &DialogueConfig,
    user_text: &str,
    language: &str,
) -> Result<String, String> {
    let system_prompt = if language == "zh" {
        "你是虚拟数字人助手，请用自然口语化的中文简短回答，只输出一句话，不要使用表情符号或舞台提示。"
    } else {
        "You are a helpful digital avatar. Reply naturally in one concise spoken sentence without emojis or stage directions."
    };

    let url = normalize_completions_url(&cfg.endpoint);
    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .connect_timeout(Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())?;

    let messages = vec![
        ChatMessage { role: "system", content: system_prompt },
        ChatMessage { role: "user", content: user_text },
    ];

    let payload_with_thinking_off = serde_json::json!({
        "model": cfg.model,
        "messages": messages,
        "max_tokens": 60,
        "stream": true,
        "thinking": { "type": "disabled" },
        "enable_thinking": false,
        "chat_template_kwargs": { "enable_thinking": false },
        "reasoning": { "enabled": false }
    });

    let mut req = client.post(&url).json(&payload_with_thinking_off);
    if !cfg.api_key.trim().is_empty() {
        req = req.bearer_auth(cfg.api_key.trim());
    }
    let mut resp = req.send().await.map_err(|e| e.to_string())?;

    if resp.status().as_u16() == 400 {
        let plain_payload = serde_json::json!({
            "model": cfg.model,
            "messages": messages,
            "max_tokens": 60,
            "stream": true
        });
        let mut req2 = client.post(&url).json(&plain_payload);
        if !cfg.api_key.trim().is_empty() {
            req2 = req2.bearer_auth(cfg.api_key.trim());
        }
        resp = req2.send().await.map_err(|e| e.to_string())?;
    }

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("LLM HTTP {}: {}", status, body));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut total_bytes = 0usize;
    let mut acc = String::new();
    let mut finish_reason = String::new();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| e.to_string())?;
        total_bytes += chunk.len();
        if total_bytes > RESPONSE_LIMIT {
            break;
        }
        buf.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf = buf[pos + 1..].to_string();
            if !line.starts_with("data:") {
                continue;
            }
            let data = line[5..].trim();
            if data == "[DONE]" {
                break;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                if let Some(choice) = v.get("choices").and_then(|c| c.get(0)) {
                    if let Some(fr) = choice.get("finish_reason").and_then(|f| f.as_str()) {
                        finish_reason = fr.to_string();
                    }
                    if let Some(delta) = choice.get("delta").and_then(|d| d.get("content")).and_then(|c| c.as_str()) {
                        acc.push_str(delta);
                        if let Some(cleaned) = clean_spoken_text(&acc) {
                            if let Some(sent) = first_sentence_match(&cleaned) {
                                return Ok(sent);
                            }
                        }
                    }
                }
            }
        }
    }

    let cleaned = clean_spoken_text(&acc)
        .unwrap_or_default()
        .trim_matches(|c| matches!(c, '\'' | '"' | '“' | '”'))
        .to_string();

    if cleaned.is_empty() {
        return Err("Empty LLM response".to_string());
    }

    if finish_reason == "length" || cleaned.chars().count() > 90 {
        let prefix: String = cleaned.chars().take(90).collect();
        let re_cut = Regex::new(r"^.{0,89}[。！？.!?]").unwrap();
        if let Some(m) = re_cut.find(&prefix) {
            return Ok(m.as_str().trim().to_string());
        }
    }

    Ok(cleaned)
}

pub async fn test_llm_connection(cfg: &DialogueConfig) -> Result<(String, u128), String> {
    let t0 = Instant::now();
    let reply = compose_reply(cfg, "Reply with a short greeting.", "en").await?;
    Ok((reply, t0.elapsed().as_millis()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_spoken_text_no_regex_panic() {
        assert_eq!(
            clean_spoken_text("<think>internal chain of thought</think>你好，很高兴认识你！").as_deref(),
            Some("你好，很高兴认识你！")
        );
        assert_eq!(
            clean_spoken_text("<THINKING>step 1\nstep 2</THINKING>Hello there!").as_deref(),
            Some("Hello there!")
        );
        assert_eq!(
            clean_spoken_text("<reasoning>plan</reasoning>Ready.").as_deref(),
            Some("Ready.")
        );
        assert_eq!(clean_spoken_text("<think>still streaming"), None);
        assert_eq!(
            clean_spoken_text("（微笑）今天天气真不错。").as_deref(),
            Some("今天天气真不错。")
        );
        assert_eq!(
            clean_spoken_text("Hello, world!").as_deref(),
            Some("Hello, world!")
        );
    }
}
