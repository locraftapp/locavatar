import { useEffect, useState } from "react";
import { Check, FolderCog, Mic2, Play, Sparkles, Trash2, Volume2 } from "lucide-react";
import { CloneVoiceModal } from "../components/CloneVoiceModal";
import { VoiceEntry } from "../lib/api";
import { formatVoiceDisplayName, formatVoiceTag, inferLanguageFromVoice } from "../lib/audio";
import { Locale, t } from "../lib/i18n";
import { isTauriEnv, mossDeleteVoice, mossPreviewVoice } from "../lib/platform";

interface VoicesViewProps {
  endpoint: string;
  modelRoot: string;
  workDir: string;
  locale: Locale;
  voices: VoiceEntry[];
  activeVoice: string;
  mossReady: boolean;
  mossError: string | null;
  onSelectVoice: (id: string) => Promise<void> | void;
  onRefreshVoices: () => void;
  onOpenModels: () => void;
}

export function VoicesView({
  endpoint,
  modelRoot,
  workDir,
  locale,
  voices,
  activeVoice,
  mossReady,
  mossError,
  onSelectVoice,
  onRefreshVoices,
  onOpenModels,
}: VoicesViewProps) {
  const [showClone, setShowClone] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [auditionId, setAuditionId] = useState<string | null>(null);
  const [auditionText, setAuditionText] = useState(
    locale === "zh"
      ? "你好，我是本地运行的 MOSS 实时语音助手。"
      : "Hello! I am running locally with MOSS-TTS-Nano."
  );
  const [auditionUrl, setAuditionUrl] = useState<string | null>(null);
  const [auditionLabel, setAuditionLabel] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (auditionUrl) URL.revokeObjectURL(auditionUrl);
    };
  }, [auditionUrl]);

  async function handleActivate(id: string) {
    setBusyId(id);
    setError(null);
    try {
      await onSelectVoice(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyId(null);
    }
  }

  async function handleAudition(v: VoiceEntry) {
    if (!isTauriEnv() || !mossReady) return;
    setAuditionId(v.id);
    setError(null);
    try {
      const lang = inferLanguageFromVoice(v);
      const text =
        auditionText.trim() ||
        (lang === "en"
          ? "Hello! This is a local MOSS-TTS voice preview."
          : "你好，这是本地 MOSS 语音合成试听。");
      const wav = await mossPreviewVoice(modelRoot, workDir, v.id, text);
      if (auditionUrl) URL.revokeObjectURL(auditionUrl);
      setAuditionUrl(URL.createObjectURL(wav));
      setAuditionLabel(formatVoiceDisplayName(v, locale));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setAuditionId(null);
    }
  }

  async function handleDelete(v: VoiceEntry) {
    if (!isTauriEnv() || !v.cloned) return;
    setBusyId(v.id);
    setError(null);
    try {
      await mossDeleteVoice(modelRoot, workDir, v.id);
      onRefreshVoices();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="page-scroll-container lc-scroll">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t(locale, "voicesTitle")}</h1>
          <p className="page-subtitle">{t(locale, "voicesSubtitle")}</p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {mossReady && (
            <span className="lc-badge success">
              <Volume2 size={13} />
              <span>{t(locale, "voicesMossBadge")}</span>
            </span>
          )}
          <button
            type="button"
            className="lc-btn-primary"
            disabled={!mossReady}
            onClick={() => setShowClone(true)}
          >
            <Sparkles size={15} />
            <span>{t(locale, "cloneVoice")}</span>
          </button>
        </div>
      </div>

      {!mossReady && (
        <div
          className="lc-card"
          style={{
            marginTop: 14,
            flexDirection: "row",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <div>
            <div style={{ fontWeight: 600, fontSize: 13 }}>{t(locale, "voicesMossMissing")}</div>
            {mossError && (
              <div className="page-subtitle" style={{ marginTop: 4 }}>
                {mossError}
              </div>
            )}
          </div>
          <button type="button" className="lc-btn-secondary" onClick={onOpenModels}>
            <FolderCog size={14} />
            <span>{t(locale, "voicesGoModels")}</span>
          </button>
        </div>
      )}

      {mossReady && isTauriEnv() && (
        <div className="lc-card" style={{ marginTop: 14 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <input
              className="lc-input"
              placeholder={t(locale, "voicesAuditionPlaceholder")}
              value={auditionText}
              onChange={(e) => setAuditionText(e.target.value)}
            />
          </div>
          {auditionUrl && (
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <span className="lc-badge accent">{auditionLabel}</span>
              <audio controls autoPlay src={auditionUrl} style={{ flex: 1, height: 34 }} />
            </div>
          )}
        </div>
      )}

      {error && (
        <div
          className="lc-badge danger"
          style={{ borderRadius: 8, padding: "8px 12px", marginTop: 12 }}
        >
          {error}
        </div>
      )}

      <div className="cards-grid">
        {voices.map((v) => {
          const isActive = activeVoice === v.id;
          const tag = formatVoiceTag(v, locale);
          const displayName = formatVoiceDisplayName(v, locale);
          const isAuditioning = auditionId === v.id;
          return (
            <div key={v.id} className="lc-card">
              <div className="lc-card-header">
                <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                  <Mic2 size={16} style={{ flexShrink: 0 }} />
                  <span
                    style={{
                      fontWeight: 600,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                    title={displayName}
                  >
                    {displayName}
                  </span>
                </div>
                {tag && (
                  <span className={`lc-badge ${v.cloned ? "accent" : "neutral"}`}>{tag}</span>
                )}
              </div>

              <div className="page-subtitle">ID: {v.id}</div>

              <div style={{ display: "flex", gap: 8, marginTop: "auto" }}>
                <button
                  type="button"
                  className={isActive ? "lc-btn-secondary" : "lc-btn-primary"}
                  style={{ flex: 1 }}
                  disabled={isActive || busyId === v.id}
                  onClick={() => void handleActivate(v.id)}
                >
                  {isActive && <Check size={14} />}
                  <span>{isActive ? t(locale, "activeVoice") : t(locale, "useVoice")}</span>
                </button>

                {isTauriEnv() && mossReady && (
                  <button
                    type="button"
                    className="lc-btn-secondary"
                    disabled={auditionId !== null}
                    onClick={() => void handleAudition(v)}
                  >
                    <Play size={13} />
                    <span>
                      {isAuditioning ? t(locale, "voicesAuditioning") : t(locale, "voicesAuditionBtn")}
                    </span>
                  </button>
                )}

                {v.cloned && isTauriEnv() && (
                  <button
                    type="button"
                    className="lc-btn-danger"
                    title={t(locale, "voicesDeleteBtn")}
                    disabled={busyId === v.id}
                    onClick={() => void handleDelete(v)}
                  >
                    <Trash2 size={13} />
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {showClone && (
        <CloneVoiceModal
          endpoint={endpoint}
          modelRoot={modelRoot}
          workDir={workDir}
          locale={locale}
          onClose={() => setShowClone(false)}
          onSaved={(voice) => {
            onRefreshVoices();
            void onSelectVoice(voice);
          }}
        />
      )}
    </div>
  );
}
