import { useEffect, useRef, useState } from "react";
import {
  ChevronRight,
  Gauge,
  MessageSquare,
  Mic,
  MicOff,
  Play,
  Plus,
  Square,
  Upload,
  UserRound,
} from "lucide-react";
import { CloneVoiceModal } from "../components/CloneVoiceModal";
import {
  buildApiUrl,
  LiveMetrics,
  LlmModelConfig,
  ServerStatus,
  updatePortrait,
  VoiceEntry,
} from "../lib/api";
import { formatVoiceDisplayName, inferLanguageFromVoice } from "../lib/audio";
import { Locale, t } from "../lib/i18n";
import { getDefaultPosterBlob, isTauriEnv, mossPreviewVoice } from "../lib/platform";

interface LiveWorkspaceProps {
  endpoint: string;
  modelRoot: string;
  workDir: string;
  defaultImagePath: string;
  locale: Locale;
  status: ServerStatus | null;
  online: boolean;
  voices: VoiceEntry[];
  activeVoice: string;
  mossReady: boolean;
  llmModels: LlmModelConfig[];
  selectedLlmId: string;
  onSelectLlmId: (id: string) => void;
  onSelectVoice: (voiceId: string) => Promise<void> | void;
  onRefreshVoices: () => void;
  onRefreshStatus: () => void;
}

function formatSizePresetLabel(preset: string, locale: Locale): string {
  const m = preset.match(/^(\d+)x(\d+)$/i);
  if (m) {
    return locale === "zh" ? `短边 ${m[1]} ×${m[2]} 超分` : `Short ${m[1]} ×${m[2]} SR`;
  }
  return locale === "zh" ? `短边 ${preset} 原生` : `Short ${preset} native`;
}

function estimateOutputDims(preset: string, status: ServerStatus | null): string {
  if (status?.output_width && status?.output_height) {
    return `${status.output_width} × ${status.output_height}`;
  }
  const m = preset.match(/^(\d+)(?:x(\d+))?$/i);
  if (!m) return "—";
  const short = Number(m[1]);
  const scale = m[2] ? Number(m[2]) : 1;
  const outW = short * scale;
  const outH = Math.round((short * 16) / 9 / 32) * 32 * scale;
  return `${outW} × ${outH}`;
}

export function LiveWorkspace({
  endpoint,
  modelRoot,
  workDir,
  defaultImagePath,
  locale,
  status,
  online,
  voices,
  activeVoice,
  mossReady,
  llmModels,
  selectedLlmId,
  onSelectLlmId,
  onSelectVoice,
  onRefreshVoices,
  onRefreshStatus,
}: LiveWorkspaceProps) {
  const [size, setSize] = useState("480x2");
  const [fit, setFit] = useState<"pad" | "crop">("pad");
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [previewThumb, setPreviewThumb] = useState<string | null>(null);
  const [defaultPosterUrl, setDefaultPosterUrl] = useState<string | null>(null);
  const [applyingPortrait, setApplyingPortrait] = useState(false);

  const [callState, setCallState] = useState<"idle" | "connecting" | "connected">("idle");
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
  const audioCtxRef = useRef<AudioContext | null>(null);
  const micProcRef = useRef<ScriptProcessorNode | null>(null);
  const nextAudioTimeRef = useRef<number>(0);
  const micStreamRef = useRef<MediaStream | null>(null);
  const endpointAtRef = useRef<number>(0);
  const [nativeStreamActive, setNativeStreamActive] = useState(false);

  const activeVoiceObj = voices.find((v) => v.id === activeVoice) ?? null;
  const inferredLanguage = inferLanguageFromVoice(activeVoiceObj);

  // Load default demo portrait from local repo assets so the stage looks alive even before connecting
  useEffect(() => {
    let active = true;
    let objUrl: string | null = null;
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
  }, []);

  const posterUrl = previewThumb
    ? previewThumb
    : online
      ? `${buildApiUrl(endpoint, "/api/avatar-live/poster")}?v=${status?.avatar_width ?? 0}x${status?.avatar_height ?? 0}`
      : defaultPosterUrl ?? undefined;

  const hasPendingPortrait =
    Boolean(pendingFile) ||
    (status?.size !== undefined && size !== status.size) ||
    (status?.fit !== undefined && fit !== status.fit);

  async function handleApplyPortrait() {
    setApplyingPortrait(true);
    setErrorMsg(null);
    try {
      await updatePortrait(endpoint, { size, fit, file: pendingFile });
      setPendingFile(null);
      if (previewThumb) {
        URL.revokeObjectURL(previewThumb);
        setPreviewThumb(null);
      }
      onRefreshStatus();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setApplyingPortrait(false);
    }
  }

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
      if (type) setLivePhase(type);

      if (type === "partial" || type === "transcript") {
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

  function renderNativeAvPacket(buf: ArrayBuffer) {
    const view = new DataView(buf);
    if (view.byteLength < 17 || view.getUint8(0) !== 0x01) return;
    const width = view.getUint32(1, true);
    const height = view.getUint32(5, true);
    const rgbLen = view.getUint32(9, true);
    const pcmLen = view.getUint32(13, true);

    const canvas = canvasRef.current;
    if (canvas && rgbLen === width * height * 3) {
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      const ctx = canvas.getContext("2d");
      if (ctx) {
        const imgData = ctx.createImageData(width, height);
        const rgb = new Uint8Array(buf, 17, rgbLen);
        const dst = imgData.data;
        for (let i = 0, j = 0; i < rgbLen; i += 3, j += 4) {
          dst[j] = rgb[i];
          dst[j + 1] = rgb[i + 1];
          dst[j + 2] = rgb[i + 2];
          dst[j + 3] = 255;
        }
        ctx.putImageData(imgData, 0, 0);
      }
    }

    const actx = audioCtxRef.current;
    if (actx && pcmLen >= 4) {
      const pcmOffset = 17 + rgbLen;
      const samples = pcmLen / 4;
      const audioBuf = actx.createBuffer(2, samples, 48000);
      const ch0 = audioBuf.getChannelData(0);
      const ch1 = audioBuf.getChannelData(1);
      for (let i = 0; i < samples; i++) {
        ch0[i] = view.getInt16(pcmOffset + i * 4, true) / 32768.0;
        ch1[i] = view.getInt16(pcmOffset + i * 4 + 2, true) / 32768.0;
      }
      const src = actx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(actx.destination);
      const now = actx.currentTime;
      const startAt = Math.max(now + 0.02, nextAudioTimeRef.current);
      src.start(startAt);
      nextAudioTimeRef.current = startAt + audioBuf.duration;
    }
  }

  function startNativeWs(mic: MediaStream): Promise<boolean> {
    return new Promise((resolve) => {
      const httpUrl = buildApiUrl(endpoint, "/api/avatar-live/native-ws");
      const wsUrl = httpUrl.startsWith("http")
        ? httpUrl.replace(/^http/, "ws")
        : `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}${httpUrl}`;

      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      let settled = false;

      ws.onopen = () => {
        settled = true;
        wsRef.current = ws;
        setNativeStreamActive(true);

        const actx = new AudioContext({ sampleRate: 48000 });
        audioCtxRef.current = actx;
        nextAudioTimeRef.current = actx.currentTime;

        const micSrc = actx.createMediaStreamSource(mic);
        const proc = actx.createScriptProcessor(1024, 1, 1);
        micProcRef.current = proc;
        const ratio = actx.sampleRate / 16000;
        proc.onaudioprocess = (ev) => {
          if (ws.readyState !== WebSocket.OPEN) return;
          const input = ev.inputBuffer.getChannelData(0);
          const outLen = Math.floor(input.length / ratio);
          const out = new Int16Array(outLen);
          for (let i = 0; i < outLen; i++) {
            const s = Math.max(-1, Math.min(1, input[Math.floor(i * ratio)]));
            out[i] = s < 0 ? s * 32768 : s * 32767;
          }
          ws.send(out.buffer);
        };
        micSrc.connect(proc);
        proc.connect(actx.destination);

        const activeLlm = llmModels.find((m) => m.id === selectedLlmId) ?? null;
        ws.send(
          JSON.stringify({
            type: "start",
            language: inferredLanguage,
            llm: activeLlm
              ? {
                  endpoint: activeLlm.endpoint,
                  model: activeLlm.model,
                  api_key: activeLlm.api_key,
                }
              : null,
          })
        );
        resolve(true);
      };

      ws.onmessage = (ev) => {
        if (typeof ev.data === "string") {
          handleDataEvent(ev.data);
        } else if (ev.data instanceof ArrayBuffer) {
          renderNativeAvPacket(ev.data);
        }
      };

      ws.onerror = () => {
        if (!settled) {
          settled = true;
          resolve(false);
        }
      };

      ws.onclose = () => {
        if (settled) {
          stopCall();
        }
      };
    });
  }

  async function startCall() {
    if (!online || callState !== "idle") return;
    setErrorMsg(null);
    setCallState("connecting");

    try {
      const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStreamRef.current = mic;

      const okNative = await startNativeWs(mic);
      if (okNative) {
        setCallState("connected");
        setLivePhase("ready");
        return;
      }

      const pc = new RTCPeerConnection({ iceServers: [] });
      pcRef.current = pc;

      pc.addTransceiver("video", { direction: "recvonly" });
      mic.getAudioTracks().forEach((tr) => pc.addTrack(tr, mic));

      const dc = pc.createDataChannel("avatar");
      dc.onmessage = (msg) => handleDataEvent(String(msg.data));

      pc.ontrack = (ev) => {
        if (videoRef.current && ev.streams[0]) {
          videoRef.current.srcObject = ev.streams[0];
          void videoRef.current.play().catch(() => {});
        }
      };

      pc.onconnectionstatechange = () => {
        if (pc.connectionState === "failed" || pc.connectionState === "closed") {
          stopCall();
        }
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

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
      setCallState("connected");
      setLivePhase("ready");
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
      stopCall();
    }
  }

  function stopCall() {
    if (wsRef.current) {
      try {
        wsRef.current.send(JSON.stringify({ type: "stop" }));
      } catch {
        // ignore
      }
      wsRef.current.close();
      wsRef.current = null;
    }
    micProcRef.current?.disconnect();
    micProcRef.current = null;
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    setNativeStreamActive(false);

    pcRef.current?.close();
    pcRef.current = null;
    micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    micStreamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCallState("idle");
    setMuted(false);
    setLivePhase("idle");
  }

  function toggleMute() {
    const next = !muted;
    micStreamRef.current?.getAudioTracks().forEach((tr) => {
      tr.enabled = !next;
    });
    setMuted(next);
  }

  const stageLabel = (() => {
    if (!online) return locale === "zh" ? "等待本地服务" : "Engine Offline";
    const key = callState === "connected" ? livePhase : status?.phase ?? "ready";
    const zhMap: Record<string, string> = {
      loading: "正在加载模型",
      generating_idle: "正在生成待机动作",
      generating_intro: "正在生成自我介绍",
      ready: "等待开始对话",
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

  const outputText = estimateOutputDims(size, status);
  const avatarDimsHint =
    status?.avatar_width && status?.avatar_height
      ? `${status.avatar_width} × ${status.avatar_height}`
      : "";
  const headline =
    metrics.endToSpeakMs !== undefined ? `${(metrics.endToSpeakMs / 1000).toFixed(2)} s` : "—";

  const micHint =
    callState !== "connected"
      ? locale === "zh"
        ? "尚未连接麦克风"
        : "Microphone not connected"
      : muted
        ? locale === "zh"
          ? "麦克风已静音"
          : "Microphone muted"
        : locale === "zh"
          ? "可以开口说话"
          : "Speak anytime";

  const replyHint =
    callState !== "connected"
      ? locale === "zh"
        ? "说一句开始对话"
        : "Say something to start"
      : livePhase === "endpoint" || livePhase === "reacting"
        ? locale === "zh"
          ? "正在生成回复"
          : "Generating reply"
        : locale === "zh"
          ? "等你说完"
          : "Listening…";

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
                {avatarDimsHint || formatSizePresetLabel(size, locale)}
              </span>
            </button>

            {portraitOpen && (
              <div className="demo-card-body">
                <div className="demo-portrait-row">
                  <div
                    className="demo-portrait-thumb"
                    onClick={() => fileInputRef.current?.click()}
                    title={t(locale, "changePortrait")}
                  >
                    {posterUrl ? <img src={posterUrl} alt="Portrait" /> : <UserRound size={20} />}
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
                        disabled={!online || !hasPendingPortrait || applyingPortrait || callState !== "idle"}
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
                    <p className="demo-note">
                      {pendingFile
                        ? pendingFile.name
                        : locale === "zh"
                          ? "默认形象，建议竖向人像。"
                          : "Default portrait. Vertical works best."}
                    </p>
                  </div>
                </div>

                <div className="demo-field-row" style={{ marginTop: 10 }}>
                  <label className="demo-field">
                    <span>{locale === "zh" ? "分辨率（短边）" : "Size (short side)"}</span>
                    <select
                      value={size}
                      disabled={applyingPortrait}
                      onChange={(e) => setSize(e.target.value)}
                    >
                      {(status?.sizes ?? ["288x2", "384x2", "480x2", "512", "640", "768"]).map((s) => (
                        <option key={s} value={s}>
                          {formatSizePresetLabel(s, locale)}
                        </option>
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

                <p className="demo-note" style={{ marginTop: 8 }}>
                  {locale === "zh"
                    ? `等比缩放并 32 对齐，输出 ${outputText}。`
                    : `Scaled & 32-aligned, output ${outputText}.`}
                </p>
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
              {callState === "idle" ? (
                <button
                  type="button"
                  className="demo-btn demo-btn-primary demo-btn-wide"
                  disabled={!online || status?.phase !== "ready"}
                  onClick={() => void startCall()}
                >
                  <Mic size={15} />
                  <span>{t(locale, "startCall")}</span>
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className="demo-btn demo-btn-primary"
                    style={{ flex: 1 }}
                    disabled={callState !== "connected"}
                    onClick={toggleMute}
                  >
                    {muted ? <MicOff size={15} /> : <Mic size={15} />}
                    <span>{muted ? t(locale, "unmuteMic") : t(locale, "muteMic")}</span>
                  </button>
                  <button type="button" className="demo-btn demo-btn-quiet" onClick={stopCall}>
                    <Square size={13} />
                    <span>{locale === "zh" ? "结束" : "Stop"}</span>
                  </button>
                </>
              )}
            </div>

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
              <img className="demo-stage-poster" src={posterUrl} alt="Avatar" />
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
              <em>24 fps</em>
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
