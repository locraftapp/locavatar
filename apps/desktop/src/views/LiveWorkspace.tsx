import { useEffect, useRef, useState } from "react";
import bundledPortrait from "../../src-tauri/resources/portrait.png";
import {
  ChevronRight,
  Cpu,
  Download,
  Gauge,
  MessageSquare,
  Mic,
  MicOff,
  Play,
  Plus,
  Send,
  Square,
  Upload,
  UserRound,
} from "lucide-react";
import { CloneVoiceModal } from "../components/CloneVoiceModal";
import type { SettingsTab } from "../components/SettingsModal";
import {
  buildApiUrl,
  LiveMetrics,
  LlmModelConfig,
  ServerStatus,
  switchVideoEngine,
  updatePortrait,
  VideoEngineOption,
  VoiceEntry,
} from "../lib/api";
import { formatVoiceDisplayName, inferLanguageFromVoice } from "../lib/audio";
import { DialogueInput, type DialogueMode, type MicIssue } from "../lib/dialogueInput";
import { Locale, t } from "../lib/i18n";
import { decodeNativeFrame, NativeVideoPlayout, scheduleNativeAudio, type NativeVideoFrame } from "../lib/nativeVideoPlayout";
import { OpaqueRgbPixels } from "../lib/nativeVideoPixels";
import { getDefaultPosterBlob, isTauriEnv, mossPreviewVoice } from "../lib/platform";

interface LiveWorkspaceProps {
  endpoint: string;
  modelRoot: string;
  workDir: string;
  defaultImagePath: string;
  locale: Locale;
  status: ServerStatus | null;
  online: boolean;
  videoAvailable?: boolean;
  voices: VoiceEntry[];
  activeVoice: string;
  mossReady: boolean;
  llmModels: LlmModelConfig[];
  selectedLlmId: string;
  onSelectLlmId: (id: string) => void;
  onSelectVoice: (voiceId: string) => Promise<void> | void;
  onRefreshVoices: () => void;
  onRefreshStatus: () => Promise<void> | void;
  onOpenSettings?: (tab?: SettingsTab) => void;
}

// The wire API encodes native short side and optional post-processing
// in one preset. Keep them separate in the UI, gated by the live engine.
function nativeSide(preset: string) {
  return preset.replace(/x2$/, "");
}

export function LiveWorkspace({
  endpoint,
  modelRoot,
  workDir,
  defaultImagePath,
  locale,
  status,
  online,
  videoAvailable = true,
  voices,
  activeVoice,
  mossReady,
  llmModels,
  selectedLlmId,
  onSelectLlmId,
  onSelectVoice,
  onRefreshVoices,
  onRefreshStatus,
  onOpenSettings,
}: LiveWorkspaceProps) {
  const [size, setSize] = useState("288");
  const [fit, setFit] = useState<"pad" | "crop">("pad");
  const [switchingEngine, setSwitchingEngine] = useState(false);
  const [engineNotice, setEngineNotice] = useState<{
    kind: "info" | "warn" | "error";
    text: string;
    actionTab?: SettingsTab;
    actionLabel?: string;
  } | null>(null);
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [appliedFileName, setAppliedFileName] = useState("");
  const [previewThumb, setPreviewThumb] = useState<string | null>(null);
  const [defaultPosterUrl, setDefaultPosterUrl] = useState<string | null>(null);
  const [applyingPortrait, setApplyingPortrait] = useState(false);
  const [posterRevision, setPosterRevision] = useState(0);
  const [failedServerPoster, setFailedServerPoster] = useState<string | null>(null);
  const [failedPreview, setFailedPreview] = useState<string | null>(null);

  const [callState, setCallState] = useState<"idle" | "connecting" | "connected">("idle");
  const [draft, setDraft] = useState("");
  const [input] = useState(() => new DialogueInput());
  const [inputMode, setInputMode] = useState<DialogueMode>("text");
  const [requestingMic, setRequestingMic] = useState(false);
  const [micIssue, setMicIssue] = useState<MicIssue | null>(null);
  const [sending, setSending] = useState(false);
  const pendingText = useRef<string | null>(null);
  const composing = useRef(false);
  const callId = useRef(0);
  const [livePhase, setLivePhase] = useState<string>("idle");
  const [muted, setMuted] = useState(false);
  const [userTranscript, setUserTranscript] = useState("");
  const [avatarReply, setAvatarReply] = useState("");
  const [metrics, setMetrics] = useState<LiveMetrics>({});
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [showCloneModal, setShowCloneModal] = useState(false);
  const [portraitOpen, setPortraitOpen] = useState(true);
  const [dialogueConfigOpen, setDialogueConfigOpen] = useState(true);
  const [auditioning, setAuditioning] = useState(false);
  const auditionAudioRef = useRef<HTMLAudioElement | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const configuredVoiceRef = useRef("");
  const audioCtxRef = useRef<AudioContext | null>(null);
  const micProcRef = useRef<ScriptProcessorNode | null>(null);
  const nextAudioTimeRef = useRef<number>(0);
  const playout = useRef(new NativeVideoPlayout<NativeVideoFrame>()).current;
  const refreshRef = useRef<number | null>(null);
  const imageDataRef = useRef<{ image: ImageData; pixels: OpaqueRgbPixels } | null>(null);
  const micSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const endpointAtRef = useRef<number>(0);
  const [nativeStreamActive, setNativeStreamActive] = useState(false);

  const activeVoiceObj = voices.find((v) => v.id === activeVoice) ?? null;
  const inferredLanguage = inferLanguageFromVoice(activeVoiceObj);

  // A bundled portrait is always available; optionally load a configured portrait.
  useEffect(() => {
    let active = true;
    let objUrl: string | null = null;
    setDefaultPosterUrl(null);
    if (!defaultImagePath) return;
    void getDefaultPosterBlob(defaultImagePath).then((blob) => {
      if (!active || !blob) return;
      objUrl = URL.createObjectURL(blob);
      setDefaultPosterUrl(objUrl);
    });
    return () => {
      active = false;
      if (objUrl) URL.revokeObjectURL(objUrl);
    };
  }, [defaultImagePath]);

  useEffect(() => {
    if (status) {
      if (status.size) setSize(status.size);
      if (status.fit) setFit(status.fit);
    }
  }, [status?.size, status?.fit]);

  useEffect(() => {
    return () => {
      stopCall();
    };
  }, [endpoint]);

  const ready = online && status?.phase === "ready" && !applyingPortrait && !switchingEngine;
  const canApply = online && !status?.busy && !requestingMic && !switchingEngine && callState === "idle" &&
    (ready || status?.phase === "error");

  const videoEngines: VideoEngineOption[] = (() => {
    const fallback: VideoEngineOption[] = [
      { key: "vidu-s3", name: "Vidu S3 Avatar Mini", available: true },
      { key: "h3", name: "SenseNova-Realita (H3)", available: false, models_ready: false, binary_ready: false },
    ];
    const reported = status?.video_engines;
    if (!reported || reported.length === 0) return fallback;
    const list = [...reported];
    if (!list.some((item) => item.key === "h3")) {
      list.push(fallback[1]);
    }
    return list;
  })();
  const activeVideoEngine = status?.video_engine || "vidu-s3";
  const activeEngineOption = videoEngines.find((e) => e.key === activeVideoEngine);
  const activeEngineShortName =
    activeVideoEngine === "h3"
      ? "Realita H3"
      : activeVideoEngine === "vidu-s3"
        ? "Vidu S3"
        : activeEngineOption?.name || activeVideoEngine;

  async function handleSelectVideoEngine(nextEngine: string) {
    if (!nextEngine || switchingEngine || applyingPortrait) return;
    if (nextEngine === activeVideoEngine) {
      setEngineNotice(null);
      return;
    }
    const targetOption = videoEngines.find((e) => e.key === nextEngine);
    if (targetOption && targetOption.available === false) {
      const needsModels = targetOption.models_ready === false;
      const needsBinary = targetOption.binary_ready === false;
      if (needsModels) {
        setEngineNotice({
          kind: "warn",
          text: zh
            ? "尚未下载 SenseNova-Realita (H3) 模型，请前往「设置 → 模型管理」下载后再切换。"
            : "SenseNova-Realita (H3) models are not downloaded yet. Install them in Settings → Models.",
          actionTab: "models",
          actionLabel: t(locale, "goDownloadH3Models"),
        });
      } else if (needsBinary) {
        setEngineNotice({
          kind: "warn",
          text: zh
            ? "未检测到 Realita H3 推理引擎 (h3_stream_daemon)，请在「设置 → 引擎与服务」中配置路径。"
            : "h3_stream_daemon binary not found. Configure its path in Settings → Engine.",
          actionTab: "engine",
          actionLabel: t(locale, "goEngineSettings"),
        });
      } else {
        setEngineNotice({
          kind: "warn",
          text: targetOption.reason || t(locale, "videoModelSwitchFailed"),
          actionTab: "models",
          actionLabel: t(locale, "goDownloadH3Models"),
        });
      }
      return;
    }
    if (callState !== "idle") {
      setEngineNotice({
        kind: "warn",
        text: zh ? "请先结束当前对话再切换视频模型。" : "End the active call before switching video models.",
      });
      return;
    }
    setSwitchingEngine(true);
    setErrorMsg(null);
    setEngineNotice({
      kind: "info",
      text: t(locale, "switchingVideoModel"),
    });
    try {
      await switchVideoEngine(endpoint, nextEngine);
      setPosterRevision((n) => n + 1);
      await onRefreshStatus();
      setEngineNotice(null);
    } catch (e) {
      const msg = e instanceof Error ? e.message : t(locale, "videoModelSwitchFailed");
      const missingModels = /model|download|incomplete/i.test(msg);
      const missingBin = /daemon|binary|engine/i.test(msg);
      setEngineNotice({
        kind: "error",
        text: msg,
        actionTab: missingModels ? "models" : missingBin ? "engine" : undefined,
        actionLabel: missingModels
          ? t(locale, "goDownloadH3Models")
          : missingBin
            ? t(locale, "goEngineSettings")
            : undefined,
      });
    } finally {
      setSwitchingEngine(false);
    }
  }
  const sizes = status?.sizes?.length ? status.sizes : ["288"];
  const nativeSizes = sizes.filter((preset) => /^\d+$/.test(preset));
  const nativeSize = nativeSide(size);
  const upscaleCapable = videoAvailable && sizes.includes(nativeSize + "x2");
  const hasUpscaler = sizes.some((preset) => preset.endsWith("x2"));
  const upscale = size.endsWith("x2") && upscaleCapable;
  const supported = sizes.includes(size) && (!size.endsWith("x2") || upscaleCapable);
  const badPreview = Boolean(previewThumb && previewThumb === failedPreview);
  const localPoster = defaultPosterUrl ?? bundledPortrait;
  const serverPoster = (ready || (online && applyingPortrait))
    ? buildApiUrl(endpoint, "/api/avatar-live/poster" + "?revision=" + posterRevision)
    : null;
  const posterUrl = serverPoster && serverPoster !== failedServerPoster ? serverPoster : localPoster;
  const thumbnailUrl = previewThumb && previewThumb !== failedPreview ? previewThumb : posterUrl;
  const markBrokenPoster = (src: string) => {
    if (src === defaultPosterUrl) setDefaultPosterUrl(null);
    else if (src === previewThumb) setFailedPreview(src);
    else if (src === serverPoster) setFailedServerPoster(src);
  };

  const hasPendingPortrait =
    Boolean(pendingFile) ||
    (status?.size !== undefined && size !== status.size) ||
    (status?.fit !== undefined && fit !== status.fit);

  function resetPortraitDraft() {
    if (applyingPortrait) return;
    setSize(status?.size ?? "288");
    setFit(status?.fit ?? "pad");
    setPendingFile(null);
    if (previewThumb) URL.revokeObjectURL(previewThumb);
    setPreviewThumb(null);
    setFailedPreview(null);
  }

  async function handleApplyPortrait() {
    if (!canApply || !hasPendingPortrait || applyingPortrait || !supported || badPreview) return;
    setApplyingPortrait(true);
    setErrorMsg(null);
    try {
      await updatePortrait(endpoint, { size, fit, file: pendingFile });
      if (pendingFile) setAppliedFileName(pendingFile.name);
      setPendingFile(null);
      if (previewThumb) {
        URL.revokeObjectURL(previewThumb);
        setPreviewThumb(null);
      }
      setPosterRevision((n) => n + 1);
      await onRefreshStatus();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setApplyingPortrait(false);
    }
  }

  // Settings can change a voice even while a call owns the socket.
  // Don't restart audio capture or rely on the ordering of legacy HTTP replies.
  useEffect(() => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || configuredVoiceRef.current === activeVoice) return;
    ws.send(JSON.stringify({ type: "voice", voice: activeVoice || undefined }));
    configuredVoiceRef.current = activeVoice;
  }, [activeVoice, callState]);

  async function handleVoiceSelect(nextVoice: string) {
    try {
      await onSelectVoice(nextVoice);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleQuickAudition() {
    if (!isTauriEnv() || !mossReady || !activeVoice || auditioning) return;
    setAuditioning(true);
    setErrorMsg(null);
    try {
      const sampleText =
        inferredLanguage === "en"
          ? "Hello! I am LocAvatar, ready to talk with you locally."
          : "你好，我是本地实时交互数字人，很高兴见到你。";
      const wav = await mossPreviewVoice(modelRoot, workDir, activeVoice, sampleText);
      const url = URL.createObjectURL(wav);
      if (auditionAudioRef.current) {
        auditionAudioRef.current.pause();
      }
      const audio = new Audio(url);
      auditionAudioRef.current = audio;
      audio.onended = () => URL.revokeObjectURL(url);
      await audio.play();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setAuditioning(false);
    }
  }

  function handleDataEvent(raw: string) {
    try {
      const ev = JSON.parse(raw) as Record<string, unknown>;
      const type = String(ev.type || ev.event || ev.stage || "");
      // Server events are finer-grained than the UI phases; fold them so the
      // stage chip never shows a raw protocol name.
      const phaseAlias: Record<string, string> = {
        partial: "listening",
        transcript: "endpoint",
        reply_text: "reacting",
        rendered: "idle",
        turn_error: "error",
      };
      if (type) setLivePhase(phaseAlias[type] ?? type);
      if (type === "speaking") playout.beginSpeech();
      if (type === "rendered" || type === "idle" || type === "turn_error" || type === "error") {
        playout.endSpeech();
        requestNativeRefresh();
      }

      if (type === "ready" && ev.mode === "text" && ev.voice_unavailable && input.stream) {
        switchToText("recognizer", false);
      }
      if (type === "turn_error" || type === "error") {
        setErrorMsg(String(ev.message || ev.error || (locale === "zh" ? "对话失败" : "Dialogue failed")));
        pendingText.current = null;
        setSending(false);
      }
      if (type === "idle" || type === "rendered") setSending(false);
      if (type === "partial" || type === "transcript") {
        if (type === "transcript" && pendingText.current === ev.text) {
          const sent = pendingText.current;
          pendingText.current = null;
          setDraft((current) => current.trim() === sent ? "" : current);
        }
        setUserTranscript(String(ev.text || ev.transcript || ""));
      } else if (type === "reply_text" || ev.reply) {
        setAvatarReply(String(ev.text || ev.reply || ""));
      } else if (type === "endpoint") {
        endpointAtRef.current = performance.now();
        setMetrics((prev) => ({
          ...prev,
          speculative: Boolean(ev.speculative),
        }));
      } else if (type === "reacting" && endpointAtRef.current > 0) {
        const dt = Math.round(performance.now() - endpointAtRef.current);
        setMetrics((prev) => ({ ...prev, firstReactionMs: dt }));
      } else if (type === "speaking") {
        const dt =
          endpointAtRef.current > 0 ? Math.round(performance.now() - endpointAtRef.current) : undefined;
        setMetrics((prev) => ({
          ...prev,
          endToSpeakMs: dt ?? prev.endToSpeakMs,
          llmMs: typeof ev.llm_ms === "number" ? Math.round(ev.llm_ms) : prev.llmMs,
          ttsMs: typeof ev.tts_ms === "number" ? Math.round(ev.tts_ms) : prev.ttsMs,
          viduFirstMs:
            typeof ev.vidu_first_ms === "number" ? Math.round(ev.vidu_first_ms) : prev.viduFirstMs,
        }));
      } else if (type === "rendered") {
        setMetrics((prev) => ({
          ...prev,
          viduTotalMs:
            typeof ev.render_ms === "number" ? Math.round(ev.render_ms) : prev.viduTotalMs,
          bufferedFrames:
            typeof ev.buffered_frames === "number" ? ev.buffered_frames : prev.bufferedFrames,
          totalFrames: typeof ev.total_frames === "number" ? ev.total_frames : prev.totalFrames,
          underrunFrames:
            typeof ev.underrun_frames === "number" ? ev.underrun_frames : prev.underrunFrames,
        }));
      }
    } catch {
      // ignore non-JSON frames
    }
  }

  function drawNativeFrame({ width, height, rgb }: NativeVideoFrame) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let target = imageDataRef.current;
    if (!target || target.image.width !== width || target.image.height !== height) {
      const image = ctx.createImageData(width, height);
      target = { image, pixels: new OpaqueRgbPixels(image.data) };
      imageDataRef.current = target;
    }
    if (target.pixels.write(rgb)) ctx.putImageData(target.image, 0, 0);
  }

  function requestNativeRefresh() {
    if (refreshRef.current !== null || !playout.needsRefresh) return;
    refreshRef.current = requestAnimationFrame(() => {
      refreshRef.current = null;
      const ctx = audioCtxRef.current;
      if (!ctx) return;
      const frame = playout.takeFrame(ctx.currentTime);
      if (frame) drawNativeFrame(frame);
      requestNativeRefresh();
    });
  }

  function renderNativeAvPacket(buf: ArrayBuffer) {
    const frame = decodeNativeFrame(buf);
    const ctx = audioCtxRef.current;
    if (!frame || !ctx) return;
    if (playout.speaking) {
      const { at, end } = scheduleNativeAudio(ctx, frame.pcm, nextAudioTimeRef.current);
      nextAudioTimeRef.current = end;
      playout.pushSpeech(frame, buf.byteLength, at, end,
        ctx.state === "running" ? ctx.currentTime : undefined);
    } else {
      // All idle packets carry zero audio; retain only the freshest picture.
      playout.pushIdle(frame);
    }
    requestNativeRefresh();
  }

  // Unlock playback from the user's click/Enter, even when no recording is requested.
  function ensurePlayback() {
    if (!audioCtxRef.current) {
      audioCtxRef.current = new AudioContext({ sampleRate: 48000 });
      nextAudioTimeRef.current = audioCtxRef.current.currentTime;
    }
    const ctx = audioCtxRef.current;
    if (ctx.state === "suspended") void ctx.resume().catch(() => {
      if (ctx === audioCtxRef.current) {
        setErrorMsg(locale === "zh" ? "无法播放声音，请检查音频设置。" : "Check your audio output.");
      }
    });
    return ctx;
  }

  function disconnectCapture() {
    const proc = micProcRef.current;
    if (proc) {
      proc.onaudioprocess = null;
      proc.disconnect();
      micProcRef.current = null;
    }
    micSourceRef.current?.disconnect();
    micSourceRef.current = null;
    setMuted(false);
  }

  function configureNative(ws: WebSocket, mode: DialogueMode) {
    disconnectCapture();
    const activeLlm = llmModels.find((m) => m.id === selectedLlmId);
    ws.send(JSON.stringify({
      type: "start", mode, language: inferredLanguage,
      // Bind the selection to the connection; the backend's default can
      // differ after startup and the user needn't reselect a saved voice.
      voice: activeVoice || undefined,
      llm: activeLlm
        ? { endpoint: activeLlm.endpoint, model: activeLlm.model, api_key: activeLlm.api_key }
        : null,
    }));
    configuredVoiceRef.current = activeVoice;
    const mic = input.stream;
    if (mode !== "voice" || !mic) return;
    try {
      const ctx = ensurePlayback();
      const source = ctx.createMediaStreamSource(mic);
      micSourceRef.current = source;
      const proc = ctx.createScriptProcessor(1024, 1, 1);
      micProcRef.current = proc;
      const ratio = ctx.sampleRate / 16000;
      proc.onaudioprocess = (ev) => {
        if (input.stream !== mic || ws.readyState !== WebSocket.OPEN) return;
        const channel = ev.inputBuffer.getChannelData(0);
        const pcm = new Int16Array(Math.floor(channel.length / ratio));
        for (let i = 0; i < pcm.length; i++) {
          const s = Math.max(-1, Math.min(1, channel[Math.floor(i * ratio)]));
          pcm[i] = s < 0 ? s * 32768 : s * 32767;
        }
        ws.send(pcm.buffer);
      };
      source.connect(proc);
      proc.connect(ctx.destination);
    } catch {
      switchToText("unavailable");
    }
  }

  function switchToText(reason: MicIssue | null = null, notify = true) {
    input.reset();
    disconnectCapture();
    setInputMode("text");
    setRequestingMic(false);
    setMicIssue(reason);
    const ws = wsRef.current;
    if (!ws || pcRef.current) {
      // Release playback after cancelled setup; legacy WebRTC cannot accept typed turns.
      stopCall();
    } else if (notify && ws.readyState === WebSocket.OPEN) {
      configureNative(ws, "text");
    }
  }

  async function selectVoice() {
    if (requestingMic || input.stream || callState === "connecting") return;
    setErrorMsg(null);
    setMicIssue(null);
    setRequestingMic(true);
    try {
      ensurePlayback();
      const selected = await input.select("voice", () => switchToText("disconnected"));
      if (!selected) return; // stopped or the user selected text while permission was pending
      setRequestingMic(false);
      if (selected.mode === "text") {
        switchToText(selected.reason ?? "unavailable", false);
        return;
      }
      setInputMode("voice");
      const ws = wsRef.current;
      if (ws?.readyState === WebSocket.OPEN) {
        configureNative(ws, "voice");
      } else {
        await startCall();
      }
    } catch (error) {
      stopCall();
      setErrorMsg(error instanceof Error ? error.message : String(error));
    }
  }

  function startNativeWs(): Promise<boolean> {
    return new Promise((resolve) => {
      const httpUrl = buildApiUrl(endpoint, "/api/avatar-live/native-ws");
      const wsUrl = httpUrl.startsWith("http")
        ? httpUrl.replace(/^http/, "ws")
        : `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}${httpUrl}`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;
      ws.binaryType = "arraybuffer";
      let opened = false;
      ws.onopen = () => {
        if (wsRef.current !== ws) return;
        opened = true;
        setNativeStreamActive(true);
        configureNative(ws, input.stream ? "voice" : "text");
        resolve(true);
      };
      ws.onmessage = (ev) => {
        if (wsRef.current !== ws) return;
        if (typeof ev.data === "string") handleDataEvent(ev.data);
        else if (ev.data instanceof ArrayBuffer) renderNativeAvPacket(ev.data);
      };
      ws.onclose = () => {
        resolve(false);
        if (wsRef.current !== ws) return;
        wsRef.current = null;
        if (opened) {
          stopCall();
          setErrorMsg(locale === "zh" ? "对话连接已断开。" : "Dialogue disconnected.");
        }
      };
    });
  }

  async function startCall() {
    if (!online || callState !== "idle") return;
    const id = ++callId.current;
    setErrorMsg(null);
    setCallState("connecting");
    try {
      ensurePlayback();
      const okNative = await startNativeWs();
      if (id !== callId.current) return;
      if (okNative) {
        setCallState("connected");
        setLivePhase("ready");
        return;
      }
      const mic = input.stream;
      if (!mic) {
        throw new Error(locale === "zh"
          ? "文字服务连接失败。请检查本地服务后重试。"
          : "Text service unavailable. Check the local service and retry.");
      }

      const pc = new RTCPeerConnection({ iceServers: [] });
      pcRef.current = pc;

      pc.addTransceiver("video", { direction: "recvonly" });
      mic.getAudioTracks().forEach((tr) => pc.addTrack(tr, mic));

      const dc = pc.createDataChannel("avatar");
      dc.onmessage = (msg) => {
        if (pcRef.current === pc) handleDataEvent(String(msg.data));
      };

      pc.ontrack = (ev) => {
        if (pcRef.current === pc && videoRef.current && ev.streams[0]) {
          videoRef.current.srcObject = ev.streams[0];
          void videoRef.current.play().catch(() => {});
        }
      };

      pc.onconnectionstatechange = () => {
        if (pcRef.current === pc && (pc.connectionState === "failed" || pc.connectionState === "closed")) {
          stopCall();
        }
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      if (id !== callId.current) return;

      const activeLlm = llmModels.find((m) => m.id === selectedLlmId) ?? null;
      const res = await fetch(buildApiUrl(endpoint, "/api/avatar-live/offer"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: offer.sdp,
          type: offer.type,
          language: inferredLanguage,
          llm: activeLlm
            ? {
                endpoint: activeLlm.endpoint,
                model: activeLlm.model,
                api_key: activeLlm.api_key,
              }
            : null,
        }),
      });

      if (!res.ok) {
        throw new Error(await res.text());
      }
      const answer = (await res.json()) as RTCSessionDescriptionInit;
      await pc.setRemoteDescription(answer);
      if (id !== callId.current) return;
      setCallState("connected");
      setLivePhase("ready");
    } catch (e) {
      if (id !== callId.current) return;
      setErrorMsg(e instanceof Error ? e.message : String(e));
      stopCall();
    }
  }

  async function sendText() {
    const text = draft.trim();
    if (!text || pendingText.current !== null || sending ||
        requestingMic || inputMode !== "text" || callState === "connecting" ||
        !ready || composing.current) return;
    if (Array.from(text).length > 2000) {
      setErrorMsg(locale === "zh" ? "每条消息最多 2000 个字符。" : "Enter at most 2000 characters.");
      return;
    }
    setErrorMsg(null);
    pendingText.current = text;
    setSending(true);
    try {
      if (callState === "idle") await startCall();
      if (pendingText.current !== text) return;
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        throw new Error(locale === "zh" ? "尚未连接文字服务。" : "Text service is not connected.");
      }
      ws.send(JSON.stringify({ type: "text", text, voice: activeVoice || undefined }));
      // Clear only after the server echoes this turn; a dropped connection keeps the draft.
    } catch (error) {
      pendingText.current = null;
      setSending(false);
      setErrorMsg(error instanceof Error ? error.message : String(error));
    }
  }

  function stopCall() {
    callId.current++;
    pendingText.current = null;
    setSending(false);
    setRequestingMic(false);
    setInputMode("text");
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "stop" }));
    ws?.close();
    disconnectCapture();
    input.reset();
    if (refreshRef.current !== null) {
      cancelAnimationFrame(refreshRef.current);
      refreshRef.current = null;
    }
    playout.reset();
    imageDataRef.current = null;
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    setNativeStreamActive(false);
    const pc = pcRef.current;
    pcRef.current = null;
    pc?.close();
    if (videoRef.current) videoRef.current.srcObject = null;
    setCallState("idle");
    setLivePhase("idle");
  }

  function toggleMute() {
    const next = !muted;
    input.stream?.getAudioTracks().forEach((track) => { track.enabled = !next; });
    setMuted(next);
  }

  const zh = locale === "zh";
  const issues: Record<MicIssue, string> = zh
    ? {
        denied: "未获麦克风权限，已切换为文字。授权后可再试语音。",
        missing: "未找到麦克风，已切换为文字。",
        unavailable: "麦克风暂不可用，已切换为文字。",
        disconnected: "麦克风已断开，已切换为文字。",
        recognizer: "语音识别不可用，已切换为文字。请检查本地 ASR 和 VAD 模型后再试语音。",
      }
    : {
        denied: "Microphone permission denied. Type instead or allow access to retry voice.",
        missing: "No microphone found. Switched to text.",
        unavailable: "Microphone unavailable. Switched to text.",
        disconnected: "Microphone disconnected. Switched to text.",
        recognizer: "Speech recognition unavailable. Switched to text. Check local ASR and VAD models before retrying voice.",
      };

  const stageLabel = (() => {
    if (applyingPortrait) return zh ? "正在应用形象设置" : "Applying changes";
    if (!online) return locale === "zh" ? "等待本地服务" : "Engine Offline";
    if (callState === "connecting") return zh ? "正在连接" : "Connecting";
    const key = callState === "connected" ? livePhase : status?.phase ?? "ready";
    if (callState === "connected" && (key === "ready" || key === "idle")) {
      if (inputMode === "text") return zh ? "等待文字输入" : "Ready for text";
      if (muted) return zh ? "已静音" : "Muted";
      return zh ? "等你开口" : "Listening";
    }
    const zhMap: Record<string, string> = {
      loading: "正在加载模型",
      generating_idle: "正在生成待机动作",
      generating_intro: "正在生成自我介绍",
      ready: "可以对话",
      connecting: "正在连接",
      idle: "等你开口",
      listening: "正在听",
      endpoint: "正在生成回复",
      reacting: "洛洛正在想",
      speaking: "洛洛正在说",
      error: "连接或生成失败",
    };
    const enMap: Record<string, string> = {
      loading: "Loading model",
      generating_idle: "Generating idle loop",
      generating_intro: "Generating intro",
      ready: "Ready",
      connecting: "Connecting",
      idle: "Listening",
      listening: "Hearing you",
      endpoint: "Replying",
      reacting: "Thinking",
      speaking: "Speaking",
      error: "Error",
    };
    return (locale === "zh" ? zhMap[key] : enMap[key]) || key;
  })();

  const outputText = ready && status?.output_width && status?.output_height
    ? String(status.output_width) + " × " + String(status.output_height)
    : "—";
  const avatarDimsHint =
    status?.avatar_width && status?.avatar_height
      ? `${status.avatar_width} × ${status.avatar_height}`
      : "";
  const headline =
    metrics.endToSpeakMs !== undefined ? `${(metrics.endToSpeakMs / 1000).toFixed(2)} s` : "—";

  const micHint = inputMode === "text"
    ? (zh ? "输入文字即可对话，无需麦克风" : "Type to chat. No microphone needed.")
    : muted
      ? (zh ? "麦克风已静音" : "Microphone muted")
      : (zh ? "可以开口说话" : "Speak anytime");
  const replyHint = sending || livePhase === "endpoint" || livePhase === "reacting"
    ? (zh ? "正在生成回复" : "Generating reply")
    : (zh ? "等待你的消息" : "Waiting for your message");

  return (
    <div className="live-page-scroll lc-scroll">
      <div className="live-layout">
        {/* Left column: collapsible Portrait + Dialogue (config collapsible) + collapsible Latency */}
        <div className="live-column">
          {/* Card 1: Avatar Portrait (fully collapsible, collapsed by default) */}
          <section className={`demo-card demo-collapsible ${portraitOpen ? "is-open" : ""}`}>
            <button
              type="button"
              className="demo-card-toggle"
              aria-expanded={portraitOpen}
              onClick={() => setPortraitOpen((v) => !v)}
            >
              <ChevronRight className="caret" size={14} />
              <UserRound size={15} className="accent-icon" />
              <span className="toggle-title">
                {locale === "zh" ? "数字人形象" : "Avatar Portrait"}
              </span>
              <span className="hint">
                {ready ? `${activeEngineShortName}${avatarDimsHint ? ` · ${avatarDimsHint}` : ""}` : activeEngineShortName}
              </span>
            </button>

            {portraitOpen && (
              <div className="demo-card-body">
                {/* Video Model Selector (Vidu S3 / SenseNova-Realita H3) */}
                <div className="video-model-block">
                  <div className="video-model-row">
                    <label className="demo-field" style={{ flex: 1 }}>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                        <Cpu size={12} />
                        {t(locale, "videoModelLabel")}
                      </span>
                      <select
                        data-video-engine
                        value={activeVideoEngine}
                        disabled={switchingEngine || applyingPortrait || !online}
                        onChange={(e) => void handleSelectVideoEngine(e.target.value)}
                      >
                        {videoEngines.map((eng) => {
                          const unavailableTag =
                            eng.available === false
                              ? eng.models_ready === false
                                ? zh
                                  ? "（未下载模型）"
                                  : " (Models missing)"
                                : zh
                                  ? "（未就绪）"
                                  : " (Unavailable)"
                              : "";
                          return (
                            <option key={eng.key} value={eng.key}>
                              {eng.name}{unavailableTag}
                            </option>
                          );
                        })}
                      </select>
                    </label>
                    {onOpenSettings && (
                      <button
                        type="button"
                        className="demo-btn demo-btn-quiet"
                        style={{ alignSelf: "flex-end", height: 32 }}
                        title={zh ? "管理与下载 Vidu S3 / Realita H3 模型" : "Manage & download video models"}
                        onClick={() => onOpenSettings("models")}
                      >
                        <Download size={13} />
                        <span>{zh ? "模型" : "Models"}</span>
                      </button>
                    )}
                  </div>
                  {engineNotice && (
                    <div className={`video-model-notice ${engineNotice.kind}`} role="status">
                      <span>{engineNotice.text}</span>
                      {engineNotice.actionTab && onOpenSettings && (
                        <button
                          type="button"
                          className="demo-btn demo-btn-quiet"
                          style={{ padding: "3px 9px", fontSize: 11.5 }}
                          onClick={() => onOpenSettings(engineNotice.actionTab)}
                        >
                          {engineNotice.actionLabel}
                        </button>
                      )}
                    </div>
                  )}
                </div>

                <div className="demo-portrait-row">
                  <div
                    className="demo-portrait-thumb"
                    onClick={() => !applyingPortrait && fileInputRef.current?.click()}
                    title={t(locale, "changePortrait")}
                  >
                    <img src={thumbnailUrl} alt="Portrait" onError={() => markBrokenPoster(thumbnailUrl)} />
                  </div>

                  <div className="demo-portrait-actions">
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      hidden
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) {
                          setPendingFile(f);
                          if (previewThumb) URL.revokeObjectURL(previewThumb);
                          setPreviewThumb(URL.createObjectURL(f));
                        }
                        e.target.value = "";
                      }}
                    />
                    <div className="demo-row">
                      <button
                        type="button"
                        className="demo-btn demo-btn-quiet"
                        disabled={applyingPortrait}
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <Upload size={14} />
                        <span>
                          {pendingFile
                            ? locale === "zh"
                              ? "重新选择"
                              : "Change"
                            : locale === "zh"
                              ? "上传图片"
                              : "Upload"}
                        </span>
                      </button>
                      <button
                        type="button"
                        className="demo-btn demo-btn-primary"
                        data-apply-portrait
                        disabled={!canApply || !hasPendingPortrait || applyingPortrait || !supported || badPreview}
                        onClick={() => void handleApplyPortrait()}
                      >
                        <span>
                          {applyingPortrait
                            ? locale === "zh"
                              ? "正在应用"
                              : "Applying"
                            : locale === "zh"
                              ? "应用并重新生成"
                              : "Apply & Regenerate"}
                        </span>
                      </button>
                    </div>
                    <p className={badPreview ? "demo-note demo-error" : "demo-note"} style={{overflowWrap:"anywhere"}}>
                      {badPreview
                        ? (zh ? "无法读取图片，请重新选择。" : "Cannot read image. Choose another.")
                        : pendingFile?.name || appliedFileName || (zh ? "建议使用竖向人像。" : "Vertical portraits work best.")}
                    </p>
                  </div>
                </div>

                <div className="demo-field-row" style={{ marginTop: 10 }}>
                  <label className="demo-field">
                    <span>{zh ? "推理短边" : "Native short side"}</span>
                    <select
                      data-native-size
                      value={nativeSize}
                      disabled={applyingPortrait || !online || !status}
                      onChange={(e) => {
                        const next = e.target.value;
                        setSize(upscale && sizes.includes(next + "x2") ? next + "x2" : next);
                      }}
                    >
                      {nativeSizes.map((side) => (
                        <option key={side} value={side}>{side} px</option>
                      ))}
                    </select>
                  </label>

                  <div className="demo-field">
                    <span>{locale === "zh" ? "长边处理" : "Long side fit"}</span>
                    <div className="demo-segmented">
                      <button
                        type="button"
                        aria-pressed={fit === "pad"}
                        disabled={applyingPortrait}
                        onClick={() => setFit("pad")}
                      >
                        {locale === "zh" ? "镜像模糊" : "Mirror blur"}
                      </button>
                      <button
                        type="button"
                        aria-pressed={fit === "crop"}
                        disabled={applyingPortrait}
                        onClick={() => setFit("crop")}
                      >
                        {locale === "zh" ? "居中裁剪" : "Center crop"}
                      </button>
                    </div>
                  </div>
                </div>

                <div className="portrait-output">
                  <label>
                    <input type="checkbox" data-upscale checked={upscale}
                      disabled={!online || !status || applyingPortrait || !upscaleCapable}
                      onChange={(e) => setSize(e.target.checked ? nativeSize + "x2" : nativeSize)}
                    />
                    {zh ? "2× 超分" : "2× SR"}
                  </label>
                  <span data-current-output>{zh ? "实际输出 " : "Output "}{outputText}</span>
                </div>
                {online && status && !upscaleCapable && (
                  <p className="demo-note">
                    {!videoAvailable
                      ? (zh ? "未检测到视频引擎" : "No video engine detected")
                      : hasUpscaler
                        ? (zh ? "此推理尺寸不支持 2×" : "2× unavailable at this size")
                        : (zh ? "NanoVSR 未安装 · 使用原生输出" : "NanoVSR not installed · native output")}
                  </p>
                )}
                {online && status && activeVideoEngine === "vidu-s3" && Number(nativeSize) > 0 && Number(nativeSize) <= 480 && (
                  <p className="demo-note">
                    {zh
                      ? "提示：Vidu S3 的 Backbone 在 1/2 尺寸运行，短边 ≤ 480（尤其 288 / 384）时背景可能出现抖动或漂移；低尺寸实时推荐使用 Realita H3，Vidu S3 推荐短边 ≥ 640。"
                      : "Note: Vidu S3 runs its Backbone at half size, so short side ≤ 480 (especially 288 / 384) may show background wobble/drift. For low-res real-time use Realita H3; Vidu S3 is most stable at ≥ 640."}
                  </p>
                )}
                {hasPendingPortrait && !applyingPortrait && (
                  <div className="portrait-pending">
                    <button type="button" data-reset-portrait className="demo-btn demo-btn-quiet"
                      onClick={resetPortraitDraft}>
                      {zh ? "撤销更改" : "Discard"}
                    </button>
                    {!badPreview && (
                      <p className="demo-note" role="status">
                        {zh ? "待应用：" : "Pending: "}{nativeSize} px · {upscale ? "2×" : (zh ? "原生" : "Native")}
                        {" · "}{fit === "crop" ? (zh ? "居中裁剪" : "Crop") : (zh ? "镜像模糊" : "Mirror blur")}
                        {" · "}{callState !== "idle" || requestingMic || status?.busy
                          ? (zh ? "请先结束对话" : "End the call first")
                          : (zh ? "应用可能重载引擎" : "May reload the engine")}
                      </p>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Card 2: Dialogue (Voice & LLM config collapsible; Call button & Transcript always visible) */}
          <section className={`demo-card demo-collapsible ${dialogueConfigOpen ? "is-open" : ""}`}>
            <button
              type="button"
              className="demo-card-toggle"
              aria-expanded={dialogueConfigOpen}
              onClick={() => setDialogueConfigOpen((v) => !v)}
            >
              <ChevronRight className="caret" size={14} />
              <MessageSquare size={15} className="accent-icon" />
              <span className="toggle-title">{locale === "zh" ? "对话" : "Dialogue"}</span>
              {!dialogueConfigOpen && activeVoiceObj && (
                <span className="hint demo-toggle-ellipsis">
                  {formatVoiceDisplayName(activeVoiceObj, locale)}
                </span>
              )}
            </button>

            {dialogueConfigOpen && (
              <div className="demo-card-body">
                <label className="demo-field">
                  <span>{t(locale, "voiceLabel")}</span>
                  <div className="demo-voice-row">
                    <select
                      value={activeVoice}
                      disabled={voices.length === 0 || callState !== "idle"}
                      onChange={(e) => void handleVoiceSelect(e.target.value)}
                    >
                      {voices.length > 0 ? (
                        voices.map((v: VoiceEntry) => (
                          <option key={v.id} value={v.id}>
                            {formatVoiceDisplayName(v, locale)}
                          </option>
                        ))
                      ) : (
                        <option value="">{t(locale, "noVoicesHint")}</option>
                      )}
                    </select>
                    {isTauriEnv() && (
                      <button
                        type="button"
                        className="demo-btn demo-btn-quiet demo-btn-icon"
                        disabled={!mossReady || !activeVoice || auditioning}
                        title={locale === "zh" ? "试听当前音色" : "Preview voice"}
                        onClick={() => void handleQuickAudition()}
                      >
                        <Play size={13} />
                      </button>
                    )}
                    <button
                      type="button"
                      className="demo-btn demo-btn-quiet"
                      disabled={(!mossReady && !online) || callState !== "idle"}
                      onClick={() => setShowCloneModal(true)}
                    >
                      <Plus size={14} />
                      <span>{locale === "zh" ? "克隆声音" : "Clone"}</span>
                    </button>
                  </div>
                </label>

                <label className="demo-field" style={{ marginTop: 10 }}>
                  <span>{locale === "zh" ? "对话模型" : "LLM Model"}</span>
                  <select
                    value={selectedLlmId}
                    disabled={callState !== "idle"}
                    onChange={(e) => onSelectLlmId(e.target.value)}
                  >
                    <option value="">
                      {locale === "zh" ? "不使用模型（内置回复）" : "No model (built-in replies)"}
                    </option>
                    {llmModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} ({m.model})
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            )}

            <div className="demo-row" style={{ marginTop: 12 }}>
              <div
                className="demo-segmented"
                role="group"
                aria-label={zh ? "输入方式" : "Input mode"}
                style={{ flex: 1 }}
              >
                <button
                  type="button"
                  aria-pressed={inputMode === "text" && !requestingMic}
                  onClick={() => {
                    if (inputMode === "voice" || requestingMic) switchToText();
                  }}
                >
                  <MessageSquare size={13} /> {zh ? "文字" : "Text"}
                </button>
                <button
                  type="button"
                  aria-pressed={inputMode === "voice" || requestingMic}
                  disabled={!ready || requestingMic || sending || callState === "connecting"}
                  onClick={() => void selectVoice()}
                >
                  <Mic size={13} /> {zh ? "语音" : "Voice"}
                </button>
              </div>
              {callState !== "idle" && (
                <button type="button" className="demo-btn demo-btn-quiet" onClick={stopCall}>
                  <Square size={13} /> <span>{zh ? "结束" : "Stop"}</span>
                </button>
              )}
            </div>

            {requestingMic ? (
              <p className="demo-note" role="status" style={{ marginTop: 8 }}>
                {zh ? "正在请求麦克风权限，可随时切回文字。" : "Waiting for microphone access. Switch back to Text at any time."}
              </p>
            ) : inputMode === "voice" ? (
              <div className="demo-row" style={{ marginTop: 10 }}>
                <button
                  type="button"
                  className="demo-btn demo-btn-primary demo-btn-wide"
                  disabled={callState !== "connected"}
                  onClick={toggleMute}
                >
                  {muted ? <MicOff size={15} /> : <Mic size={15} />}
                  <span>{muted ? t(locale, "unmuteMic") : t(locale, "muteMic")}</span>
                </button>
              </div>
            ) : (
              <>
                {micIssue && (
                  <p className="demo-note" role="status" style={{ marginTop: 8 }}>
                    {issues[micIssue]}
                  </p>
                )}
                <form
                  className="demo-row"
                  style={{ marginTop: 10 }}
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (!composing.current) void sendText();
                  }}
                >
                  <input
                    className="lc-input"
                    style={{ flex: 1, minWidth: 0 }}
                    value={draft}
                    aria-label={zh ? "文字消息" : "Text message"}
                    placeholder={zh ? "输入文字，回车发送" : "Type a message, press Enter"}
                    disabled={!ready}
                    onChange={(e) => setDraft(e.target.value)}
                    onCompositionStart={() => { composing.current = true; }}
                    onCompositionEnd={() => { composing.current = false; }}
                    onBlur={() => { composing.current = false; }}
                    onKeyDown={(e) => {
                      if (e.key !== "Enter" || e.nativeEvent.isComposing ||
                          composing.current || e.nativeEvent.keyCode === 229) return;
                      e.preventDefault();
                      void sendText();
                    }}
                  />
                  <button
                    type="submit"
                    className="demo-btn demo-btn-primary"
                    disabled={!ready || !draft.trim() || sending || callState === "connecting"}
                    title={zh ? "发送文字" : "Send text"}
                  >
                    <Send size={15} />
                    <span>{zh ? "发送" : "Send"}</span>
                  </button>
                </form>
              </>
            )}

            {errorMsg && <p className="demo-note demo-error">{errorMsg}</p>}

            <div className="demo-dialog" aria-live="polite" style={{ marginTop: 10 }}>
              <div>
                <span>{locale === "zh" ? "你" : "You"}</span>
                <p className={userTranscript ? undefined : "placeholder"}>
                  {userTranscript || micHint}
                </p>
              </div>
              <div>
                <span>{locale === "zh" ? "洛洛" : "Luo"}</span>
                <p className={avatarReply ? undefined : "placeholder"}>
                  {avatarReply || replyHint}
                </p>
              </div>
            </div>
          </section>

          {/* Card 3: Latency Telemetry (bottom of first column, collapsible) */}
          <details className="demo-log">
            <summary>
              <ChevronRight className="caret" size={14} />
              <Gauge size={15} className="accent-icon" />
              <span>{locale === "zh" ? "时延明细" : "Latency"}</span>
              <span className="headline">
                {locale === "zh" ? "说完 → 回复" : "End → Reply"} {headline}
              </span>
            </summary>
            <dl className="demo-metrics">
              <div>
                <dt>{t(locale, "metricEndToSpeak")}</dt>
                <dd>{metrics.endToSpeakMs !== undefined ? `${metrics.endToSpeakMs} ms` : "—"}</dd>
              </div>
              <div>
                <dt>{t(locale, "metricReact")}</dt>
                <dd>{metrics.firstReactionMs !== undefined ? `${metrics.firstReactionMs} ms` : "—"}</dd>
              </div>
              <div>
                <dt>{t(locale, "metricLlm")}</dt>
                <dd>{metrics.llmMs !== undefined ? `${metrics.llmMs} ms` : "—"}</dd>
              </div>
              <div>
                <dt>{t(locale, "metricTts")}</dt>
                <dd>{metrics.ttsMs !== undefined ? `${metrics.ttsMs} ms` : "—"}</dd>
              </div>
              <div>
                <dt>{t(locale, "metricViduFirst")}</dt>
                <dd>{metrics.viduFirstMs !== undefined ? `${metrics.viduFirstMs} ms` : "—"}</dd>
              </div>
              <div>
                <dt>{t(locale, "metricViduTotal")}</dt>
                <dd>{metrics.viduTotalMs !== undefined ? `${metrics.viduTotalMs} ms` : "—"}</dd>
              </div>
              <div>
                <dt>{t(locale, "metricBuffer")}</dt>
                <dd>
                  {metrics.bufferedFrames !== undefined
                    ? `${metrics.bufferedFrames} / ${metrics.totalFrames ?? "?"}`
                    : "—"}
                </dd>
              </div>
              <div>
                <dt>{t(locale, "metricUnderrun")}</dt>
                <dd>{metrics.underrunFrames !== undefined ? `${metrics.underrunFrames} f` : "—"}</dd>
              </div>
            </dl>
          </details>
        </div>

        {/* Right column: Clean Hero 9:16 vertical stage */}
        <div className="live-preview">
          <section className="demo-stage" aria-label={locale === "zh" ? "数字人画面" : "Avatar preview"}>
            {callState === "connected" ? (
              <>
                <video
                  ref={videoRef}
                  style={{ display: nativeStreamActive ? "none" : "block" }}
                  playsInline
                  autoPlay
                  poster={posterUrl}
                />
                <canvas
                  ref={canvasRef}
                  style={{ display: nativeStreamActive ? "block" : "none" }}
                />
              </>
            ) : posterUrl ? (
              <img className="demo-stage-poster" src={posterUrl} alt="Avatar" onError={() => markBrokenPoster(posterUrl)} />
            ) : (
              <div className="demo-stage-empty">
                <UserRound size={36} />
              </div>
            )}

            <div className="demo-badge top">
              <span className={`dot ${callState === "connected" ? "active" : online ? "ready" : ""}`} />
              <span>{stageLabel}</span>
            </div>

            <div className="demo-badge bottom">
              <span>{outputText}</span>
              <em title={zh ? "视频素材时间基准，非实测帧率" : "Media timebase, not measured playback"}>{zh ? "源 24 fps" : "24 fps source"}</em>
            </div>
          </section>
        </div>
      </div>

      {showCloneModal && (
        <CloneVoiceModal
          endpoint={endpoint}
          modelRoot={modelRoot}
          workDir={workDir}
          locale={locale}
          onClose={() => setShowCloneModal(false)}
          onSaved={(voice) => {
            onRefreshVoices();
            void onSelectVoice(voice);
          }}
        />
      )}
    </div>
  );
}
