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
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const endpointAtRef = useRef<number>(0);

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

  async function startCall() {
    if (!online || callState !== "idle") return;
    setErrorMsg(null);
    setCallState("connecting");

    try {
      const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStreamRef.current = mic;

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
            playsInline
            poster={posterUrl}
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
