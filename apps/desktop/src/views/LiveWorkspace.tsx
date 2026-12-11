import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Bot,
  Image as ImageIcon,
  Mic,
  MicOff,
  Phone,
  PhoneOff,
  RefreshCw,
  Sparkles,
  Volume2,
} from "lucide-react";
import { CloneVoiceModal } from "../components/CloneVoiceModal";
import { LlmModelsModal } from "../components/LlmModelsModal";
import {
  buildApiUrl,
  LiveMetrics,
  LlmModelConfig,
  ServerStatus,
  switchVoice,
  updatePortrait,
  VoiceEntry,
} from "../lib/api";
import { Locale, t } from "../lib/i18n";

interface LiveWorkspaceProps {
  endpoint: string;
  locale: Locale;
  status: ServerStatus | null;
  online: boolean;
  llmModels: LlmModelConfig[];
  onChangeLlmModels: (models: LlmModelConfig[]) => void;
  onRefreshStatus: () => void;
}

export function LiveWorkspace({
  endpoint,
  locale,
  status,
  online,
  llmModels,
  onChangeLlmModels,
  onRefreshStatus,
}: LiveWorkspaceProps) {
  const [size, setSize] = useState("288x2");
  const [fit, setFit] = useState<"pad" | "crop">("pad");
  const [language, setLanguage] = useState("zh");
  const [selectedLlmId, setSelectedLlmId] = useState("");
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [previewThumb, setPreviewThumb] = useState<string | null>(null);
  const [applyingPortrait, setApplyingPortrait] = useState(false);

  const [callState, setCallState] = useState<"idle" | "connecting" | "connected">("idle");
  const [livePhase, setLivePhase] = useState<string>("idle");
  const [muted, setMuted] = useState(false);
  const [userTranscript, setUserTranscript] = useState("");
  const [avatarReply, setAvatarReply] = useState("");
  const [metrics, setMetrics] = useState<LiveMetrics>({});
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [showCloneModal, setShowCloneModal] = useState(false);
  const [showLlmModal, setShowLlmModal] = useState(false);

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

  useEffect(() => {
    if (status) {
      if (status.size) setSize(status.size);
      if (status.fit) setFit(status.fit);
      if (status.languages?.length && !status.languages.includes(language)) {
        setLanguage(status.languages[0]);
      }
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
      : undefined;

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
      await switchVoice(endpoint, nextVoice);
      onRefreshStatus();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  }

  function handleDataEvent(raw: string) {
    try {
      const ev = JSON.parse(raw) as Record<string, unknown>;
      const type = String(ev.type || ev.event || "");
      if (type) setLivePhase(type);

      if (type === "partial" || type === "transcript") {
        setUserTranscript(String(ev.text || ""));
      } else if (type === "reply_text") {
        setAvatarReply(String(ev.text || ""));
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
      const samples = pcmLen / 4; // 48kHz stereo i16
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
            language,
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

      // Prefer native zero-Python WebSocket stream when available
      const okNative = await startNativeWs(mic);
      if (okNative) {
        setCallState("connected");
        setLivePhase("ready");
        return;
      }

      // Fallback to WebRTC for remote vidu_live.py bridge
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
          language,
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

  const phaseText = callState === "connected" ? livePhase : status?.phase ?? "offline";

  return (
    <div className="workspace-split">
      {/* Middle Controls Column (460px) */}
      <section className="workspace-controls lc-scroll">
        <div className="page-header">
          <div>
            <h1 className="page-title">{t(locale, "liveTitle")}</h1>
            <p className="page-subtitle">{t(locale, "liveSubtitle")}</p>
          </div>
        </div>

        {/* Portrait Card */}
        <div className="lc-card">
          <div className="lc-card-header">
            <h2 className="lc-card-title">
              <ImageIcon size={16} />
              <span>{t(locale, "portraitCard")}</span>
            </h2>
            {status && (
              <span className="lc-badge neutral">
                {status.output_width}×{status.output_height}
              </span>
            )}
          </div>

          <div className="portrait-row">
            <div
              className="portrait-thumb"
              onClick={() => fileInputRef.current?.click()}
              title={t(locale, "changePortrait")}
            >
              {posterUrl ? <img src={posterUrl} alt="Portrait" /> : <ImageIcon size={22} />}
            </div>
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
              }}
            />

            <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 8 }}>
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={() => fileInputRef.current?.click()}
              >
                {t(locale, "changePortrait")}
              </button>
              <div className="lc-field">
                <select
                  className="lc-select"
                  value={size}
                  onChange={(e) => setSize(e.target.value)}
                >
                  {(status?.sizes ?? ["288x2", "384x2", "480x2", "512", "640", "768"]).map(
                    (s) => (
                      <option key={s} value={s}>
                        {t(locale, "sizeLabel")}: {s}
                      </option>
                    )
                  )}
                </select>
              </div>
            </div>
          </div>

          <div className="lc-field">
            <span className="lc-label">{t(locale, "fitLabel")}</span>
            <div className="lc-segmented">
              <button
                type="button"
                className={`lc-segmented-btn ${fit === "pad" ? "active" : ""}`}
                onClick={() => setFit("pad")}
              >
                {t(locale, "fitPad")}
              </button>
              <button
                type="button"
                className={`lc-segmented-btn ${fit === "crop" ? "active" : ""}`}
                onClick={() => setFit("crop")}
              >
                {t(locale, "fitCrop")}
              </button>
            </div>
          </div>

          <button
            type="button"
            className="lc-btn-secondary"
            disabled={!online || applyingPortrait || callState !== "idle"}
            onClick={() => void handleApplyPortrait()}
          >
            <RefreshCw size={14} />
            <span>
              {applyingPortrait ? t(locale, "applyingPortrait") : t(locale, "applyPortrait")}
            </span>
          </button>
        </div>

        {/* Voice & Dialogue Card */}
        <div className="lc-card">
          <div className="lc-card-header">
            <h2 className="lc-card-title">
              <Volume2 size={16} />
              <span>{t(locale, "dialogueCard")}</span>
            </h2>
          </div>

          <div className="lc-field">
            <label className="lc-label">{t(locale, "languageLabel")}</label>
            <div className="lc-segmented">
              {(status?.languages ?? ["zh", "en"]).map((lang) => (
                <button
                  key={lang}
                  type="button"
                  className={`lc-segmented-btn ${language === lang ? "active" : ""}`}
                  disabled={callState !== "idle"}
                  onClick={() => setLanguage(lang)}
                >
                  {lang === "zh" ? "普通话" : "English"}
                </button>
              ))}
            </div>
          </div>

          <div className="lc-field">
            <label className="lc-label">{t(locale, "voiceLabel")}</label>
            <div style={{ display: "flex", gap: 8 }}>
              <select
                className="lc-select"
                value={status?.voice ?? ""}
                disabled={!online || callState !== "idle"}
                onChange={(e) => void handleVoiceSelect(e.target.value)}
              >
                {(status?.voices ?? []).map((v: VoiceEntry) => (
                  <option key={v.id} value={v.id}>
                    {v.label} {v.cloned ? "(Cloned)" : ""}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="lc-btn-secondary"
                disabled={!online || callState !== "idle"}
                onClick={() => setShowCloneModal(true)}
              >
                <Sparkles size={14} />
                <span>{t(locale, "cloneVoice")}</span>
              </button>
            </div>
          </div>

          <div className="lc-field">
            <label className="lc-label">{t(locale, "llmLabel")}</label>
            <div style={{ display: "flex", gap: 8 }}>
              <select
                className="lc-select"
                value={selectedLlmId}
                disabled={callState !== "idle"}
                onChange={(e) => setSelectedLlmId(e.target.value)}
              >
                <option value="">{t(locale, "noLlm")}</option>
                {llmModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.model})
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={() => setShowLlmModal(true)}
              >
                <Bot size={14} />
                <span>{t(locale, "manageModels")}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Call CTA Bar */}
        <div className="lc-card">
          {callState === "idle" ? (
            <button
              type="button"
              className="lc-btn-primary"
              disabled={!online || status?.phase !== "ready"}
              onClick={() => void startCall()}
            >
              <Phone size={16} />
              <span>{t(locale, "startCall")}</span>
            </button>
          ) : (
            <div style={{ display: "flex", gap: 8 }}>
              <button
                type="button"
                className="lc-btn-secondary"
                style={{ flex: 1 }}
                disabled={callState !== "connected"}
                onClick={toggleMute}
              >
                {muted ? <MicOff size={15} /> : <Mic size={15} />}
                <span>{muted ? t(locale, "unmuteMic") : t(locale, "muteMic")}</span>
              </button>
              <button
                type="button"
                className="lc-btn-danger"
                style={{ flex: 1 }}
                onClick={stopCall}
              >
                <PhoneOff size={15} />
                <span>{t(locale, "stopCall")}</span>
              </button>
            </div>
          )}

          {errorMsg && (
            <div className="lc-badge danger" style={{ borderRadius: 8, padding: "8px 10px" }}>
              {errorMsg}
            </div>
          )}
        </div>
      </section>

      {/* Right Showcase Column */}
      <section className="workspace-showcase">
        <div className="stage-frame">
          <video
            ref={videoRef}
            className="stage-video"
            style={{ display: nativeStreamActive ? "none" : "block" }}
            playsInline
            poster={posterUrl}
          />
          <canvas
            ref={canvasRef}
            className="stage-video"
            style={{ display: nativeStreamActive ? "block" : "none" }}
          />

          {!online && (
            <div
              style={{
                position: "absolute",
                inset: 0,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                color: "#d4d4dc",
                gap: 6,
                background: "rgba(19, 19, 22, 0.72)",
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 15 }}>{t(locale, "stageWaiting")}</div>
              <div style={{ fontSize: 12, opacity: 0.75 }}>{t(locale, "stageHint")}</div>
            </div>
          )}

          <div className="stage-overlay-top">
            <span className="stage-pill">
              <span className={`status-dot ${online ? "success" : "warning"}`} />
              <span>{phaseText}</span>
            </span>
            {status && (
              <span className="stage-pill">
                {status.output_width}×{status.output_height} · 24 fps
              </span>
            )}
          </div>

          {(userTranscript || avatarReply) && (
            <div className="stage-subtitles">
              {userTranscript && (
                <div className="subtitle-bubble">
                  <strong>{t(locale, "youLabel")}: </strong>
                  {userTranscript}
                </div>
              )}
              {avatarReply && (
                <div className="subtitle-bubble avatar">
                  <strong>{t(locale, "avatarLabel")}: </strong>
                  {avatarReply}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Lower Telemetry Card */}
        <div className="showcase-bottom">
          <div className="lc-card-header">
            <h3 className="lc-card-title">
              <Activity size={15} />
              <span>{t(locale, "telemetryTitle")}</span>
            </h3>
            {metrics.speculative && <span className="lc-badge accent">Speculative</span>}
          </div>

          <div className="telemetry-grid">
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricEndToSpeak")}</span>
              <span className="telemetry-v">
                {metrics.endToSpeakMs !== undefined ? `${metrics.endToSpeakMs} ms` : "—"}
              </span>
            </div>
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricReact")}</span>
              <span className="telemetry-v">
                {metrics.firstReactionMs !== undefined ? `${metrics.firstReactionMs} ms` : "—"}
              </span>
            </div>
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricLlm")}</span>
              <span className="telemetry-v">
                {metrics.llmMs !== undefined ? `${metrics.llmMs} ms` : "—"}
              </span>
            </div>
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricTts")}</span>
              <span className="telemetry-v">
                {metrics.ttsMs !== undefined ? `${metrics.ttsMs} ms` : "—"}
              </span>
            </div>
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricViduFirst")}</span>
              <span className="telemetry-v">
                {metrics.viduFirstMs !== undefined ? `${metrics.viduFirstMs} ms` : "—"}
              </span>
            </div>
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricViduTotal")}</span>
              <span className="telemetry-v">
                {metrics.viduTotalMs !== undefined ? `${metrics.viduTotalMs} ms` : "—"}
              </span>
            </div>
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricBuffer")}</span>
              <span className="telemetry-v">
                {metrics.bufferedFrames !== undefined
                  ? `${metrics.bufferedFrames} / ${metrics.totalFrames ?? "?"}`
                  : "—"}
              </span>
            </div>
            <div className="telemetry-item">
              <span className="telemetry-k">{t(locale, "metricUnderrun")}</span>
              <span className="telemetry-v">
                {metrics.underrunFrames !== undefined ? `${metrics.underrunFrames} f` : "—"}
              </span>
            </div>
          </div>
        </div>
      </section>

      {showCloneModal && (
        <CloneVoiceModal
          endpoint={endpoint}
          locale={locale}
          onClose={() => setShowCloneModal(false)}
          onSaved={() => onRefreshStatus()}
        />
      )}

      {showLlmModal && (
        <LlmModelsModal
          endpoint={endpoint}
          locale={locale}
          models={llmModels}
          onChange={onChangeLlmModels}
          onClose={() => setShowLlmModal(false)}
        />
      )}
    </div>
  );
}
