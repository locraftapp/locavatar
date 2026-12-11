import { useEffect, useState } from "react";
import {
  Activity,
  Box,
  ChevronDown,
  ChevronRight,
  Film,
  FolderOpen,
  Mic,
  RefreshCw,
  Sparkles,
  Volume2,
} from "lucide-react";
import { Locale, t } from "../lib/i18n";
import {
  inspectModelsGrouped,
  isTauriEnv,
  ModelModuleStatus,
  openPathInExplorer,
  pickFolderDialog,
} from "../lib/platform";

interface ModelsViewProps {
  locale: Locale;
  modelRoot: string;
  onChangeModelRoot: (next: string) => void;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / Math.pow(1024, idx)).toFixed(idx >= 2 ? 2 : 0)} ${units[idx]}`;
}

function moduleIcon(id: string) {
  switch (id) {
    case "video":
      return <Film size={16} />;
    case "vsr":
      return <Sparkles size={16} />;
    case "tts":
      return <Volume2 size={16} />;
    case "asr":
      return <Mic size={16} />;
    case "vad":
      return <Activity size={16} />;
    default:
      return <Box size={16} />;
  }
}

export function ModelsView({ locale, modelRoot, onChangeModelRoot }: ModelsViewProps) {
  const [modules, setModules] = useState<ModelModuleStatus[]>([]);
  const [activeModule, setActiveModule] = useState<string>("all");
  const [expandedFamilies, setExpandedFamilies] = useState<Record<string, boolean>>({
    "vidu-s3": true,
    "moss-tts-nano": true,
    nanovsr: true,
    sensevoice: true,
    "silero-vad": true,
    "minimax-h3": true,
  });
  const [scanning, setScanning] = useState(false);

  async function scan(root: string) {
    if (!root.trim()) return;
    setScanning(true);
    try {
      const res = await inspectModelsGrouped(root.trim());
      setModules(res);
    } finally {
      setScanning(false);
    }
  }

  useEffect(() => {
    void scan(modelRoot);
  }, [modelRoot]);

  const activeFamilies = modules.flatMap((m) => m.families.filter((f) => f.status === "active"));
  const readyComponents = activeFamilies.reduce((acc, f) => acc + f.ready_count, 0);
  const totalComponents = activeFamilies.reduce((acc, f) => acc + f.total_count, 0);

  const visibleModules =
    activeModule === "all" ? modules : modules.filter((m) => m.id === activeModule);

  function toggleFamily(id: string) {
    setExpandedFamilies((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  return (
    <div className="page-scroll-container lc-scroll">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t(locale, "modelsTitle")}</h1>
          <p className="page-subtitle">{t(locale, "modelsSubtitle")}</p>
        </div>
        {totalComponents > 0 && (
          <span
            className={`lc-badge ${readyComponents === totalComponents ? "success" : "warning"}`}
          >
            {readyComponents} / {totalComponents} {t(locale, "installed")}
          </span>
        )}
      </div>

      {/* Root directory bar */}
      <div className="lc-card" style={{ marginTop: 14 }}>
        <div className="lc-field">
          <label className="lc-label">{t(locale, "modelRootLabel")}</label>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              className="lc-input"
              value={modelRoot}
              onChange={(e) => onChangeModelRoot(e.target.value)}
            />
            {isTauriEnv() && (
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={async () => {
                  const dir = await pickFolderDialog();
                  if (dir) onChangeModelRoot(dir);
                }}
              >
                <FolderOpen size={14} />
              </button>
            )}
            <button
              type="button"
              className="lc-btn-secondary"
              disabled={scanning}
              onClick={() => void scan(modelRoot)}
            >
              <RefreshCw size={14} />
              <span>{t(locale, "refreshModels")}</span>
            </button>
            {isTauriEnv() && (
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={() => void openPathInExplorer(modelRoot)}
              >
                <span>{t(locale, "openFolder")}</span>
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Module filter pills */}
      <div className="module-tabs" style={{ marginTop: 14 }}>
        <button
          type="button"
          className={`module-tab ${activeModule === "all" ? "active" : ""}`}
          onClick={() => setActiveModule("all")}
        >
          <span>{t(locale, "moduleAll")}</span>
        </button>
        {modules.map((mod) => {
          const modReady = mod.families
            .filter((f) => f.status === "active")
            .reduce((s, f) => s + f.ready_count, 0);
          const modTotal = mod.families
            .filter((f) => f.status === "active")
            .reduce((s, f) => s + f.total_count, 0);
          return (
            <button
              key={mod.id}
              type="button"
              className={`module-tab ${activeModule === mod.id ? "active" : ""}`}
              onClick={() => setActiveModule(mod.id)}
            >
              {moduleIcon(mod.id)}
              <span>{locale === "zh" ? mod.name_zh : mod.name_en}</span>
              <span className="module-tab-count">
                {modReady}/{modTotal}
              </span>
            </button>
          );
        })}
      </div>

      {/* Module sections -> Model Families -> Sub-components */}
      <div className="module-sections">
        {visibleModules.map((mod) => (
          <section key={mod.id} className="module-section">
            <div className="module-section-header">
              <div className="module-section-title">
                {moduleIcon(mod.id)}
                <h2>{locale === "zh" ? mod.name_zh : mod.name_en}</h2>
              </div>
              <span className="page-subtitle" style={{ margin: 0 }}>
                {locale === "zh" ? mod.subtitle_zh : mod.subtitle_en}
              </span>
            </div>

            <div className="family-list">
              {mod.families.map((fam) => {
                const isPlanned = fam.status === "planned";
                const isExpanded = expandedFamilies[fam.id] ?? !isPlanned;
                const badgeClass =
                  fam.ready_count === fam.total_count && fam.total_count > 0
                    ? "success"
                    : fam.ready_count > 0
                      ? "accent"
                      : isPlanned
                        ? "neutral"
                        : "warning";
                const badgeLabel =
                  fam.ready_count === fam.total_count && fam.total_count > 0
                    ? `${t(locale, "installed")} · ${fam.ready_count}/${fam.total_count}`
                    : fam.ready_count > 0
                      ? `${t(locale, "partial")} · ${fam.ready_count}/${fam.total_count}`
                      : isPlanned
                        ? t(locale, "planned")
                        : `${t(locale, "missing")} · 0/${fam.total_count}`;

                return (
                  <div
                    key={fam.id}
                    className={`lc-card family-card ${isPlanned ? "planned" : ""}`}
                  >
                    <div
                      className="family-card-header"
                      onClick={() => toggleFamily(fam.id)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") toggleFamily(fam.id);
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                        {isExpanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                        <div>
                          <div style={{ fontWeight: 600, fontSize: 14 }}>{fam.name}</div>
                          <div className="page-subtitle" style={{ marginTop: 2 }}>
                            {locale === "zh" ? fam.description_zh : fam.description_en}
                          </div>
                        </div>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 10, flexShrink: 0 }}>
                        {fam.total_size_bytes > 0 && (
                          <span className="telemetry-v">{formatBytes(fam.total_size_bytes)}</span>
                        )}
                        <span className={`lc-badge ${badgeClass}`}>{badgeLabel}</span>
                      </div>
                    </div>

                    {isExpanded && (
                      <div className="subcomponent-list">
                        {fam.components.map((comp) => (
                          <div key={comp.id} className="subcomponent-row">
                            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                              <span
                                className={`status-dot ${
                                  comp.exists ? "success" : isPlanned ? "" : "warning"
                                }`}
                              />
                              <span style={{ fontWeight: 500, fontSize: 13 }}>{comp.name}</span>
                              <span className="lc-badge neutral">{comp.category}</span>
                            </div>
                            <div
                              style={{
                                display: "flex",
                                alignItems: "center",
                                gap: 12,
                                flexShrink: 0,
                              }}
                            >
                              <code className="subcomponent-path">{comp.rel_path}</code>
                              <span className="telemetry-v" style={{ minWidth: 72, textAlign: "right" }}>
                                {comp.exists ? formatBytes(comp.size_bytes) : "—"}
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
