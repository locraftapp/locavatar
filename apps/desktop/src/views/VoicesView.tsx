import { useState } from "react";
import { Check, Mic2, Sparkles } from "lucide-react";
import { CloneVoiceModal } from "../components/CloneVoiceModal";
import { ServerStatus, switchVoice, VoiceEntry } from "../lib/api";
import { Locale, t } from "../lib/i18n";

interface VoicesViewProps {
  endpoint: string;
  locale: Locale;
  status: ServerStatus | null;
  online: boolean;
  onRefreshStatus: () => void;
}

export function VoicesView({
  endpoint,
  locale,
  status,
  online,
  onRefreshStatus,
}: VoicesViewProps) {
  const [showClone, setShowClone] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);

  async function handleActivate(id: string) {
    setBusyId(id);
    try {
      await switchVoice(endpoint, id);
      onRefreshStatus();
    } finally {
      setBusyId(null);
    }
  }

  const voices: VoiceEntry[] = status?.voices ?? [];

  return (
    <div className="page-scroll-container lc-scroll">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t(locale, "voicesTitle")}</h1>
          <p className="page-subtitle">{t(locale, "voicesSubtitle")}</p>
        </div>
        <button
          type="button"
          className="lc-btn-primary"
          disabled={!online}
          onClick={() => setShowClone(true)}
        >
          <Sparkles size={15} />
          <span>{t(locale, "cloneVoice")}</span>
        </button>
      </div>

      {!online && (
        <div className="lc-card" style={{ marginTop: 16 }}>
          <span className="page-subtitle">{t(locale, "stageHint")}</span>
        </div>
      )}

      <div className="cards-grid">
        {voices.map((v) => {
          const isActive = status?.voice === v.id;
          return (
            <div key={v.id} className="lc-card">
              <div className="lc-card-header">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Mic2 size={16} />
                  <span style={{ fontWeight: 600 }}>{v.label}</span>
                </div>
                {v.cloned && <span className="lc-badge accent">Cloned</span>}
              </div>

              <div className="page-subtitle">
                ID: {v.id} {v.gender ? `· ${v.gender}` : ""}
              </div>

              <button
                type="button"
                className={isActive ? "lc-btn-secondary" : "lc-btn-primary"}
                disabled={isActive || busyId === v.id || !online}
                onClick={() => void handleActivate(v.id)}
              >
                {isActive && <Check size={14} />}
                <span>{isActive ? t(locale, "activeVoice") : t(locale, "useVoice")}</span>
              </button>
            </div>
          );
        })}
      </div>

      {showClone && (
        <CloneVoiceModal
          endpoint={endpoint}
          locale={locale}
          onClose={() => setShowClone(false)}
          onSaved={() => onRefreshStatus()}
        />
      )}
    </div>
  );
}
