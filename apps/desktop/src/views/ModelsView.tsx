import { useEffect, useState } from "react";
import { Box, FolderOpen, RefreshCw } from "lucide-react";
import { Locale, t } from "../lib/i18n";
import {
  inspectModels,
  isTauriEnv,
  ModelComponentStatus,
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

export function ModelsView({ locale, modelRoot, onChangeModelRoot }: ModelsViewProps) {
  const [items, setItems] = useState<ModelComponentStatus[]>([]);
  const [scanning, setScanning] = useState(false);

  async function scan(root: string) {
    if (!root.trim()) return;
    setScanning(true);
    try {
      const res = await inspectModels(root.trim());
      setItems(res);
    } finally {
      setScanning(false);
    }
  }

  useEffect(() => {
    void scan(modelRoot);
  }, [modelRoot]);

  const readyCount = items.filter((i) => i.exists).length;

  return (
    <div className="page-scroll-container lc-scroll">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t(locale, "modelsTitle")}</h1>
          <p className="page-subtitle">{t(locale, "modelsSubtitle")}</p>
        </div>
        {items.length > 0 && (
          <span className={`lc-badge ${readyCount === items.length ? "success" : "warning"}`}>
            {readyCount} / {items.length} {t(locale, "installed")}
          </span>
        )}
      </div>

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

      <div className="cards-grid">
        {items.map((m) => (
          <div key={m.id} className="lc-card">
            <div className="lc-card-header">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Box size={16} />
                <span style={{ fontWeight: 600 }}>{m.name}</span>
              </div>
              <span className={`lc-badge ${m.exists ? "success" : "warning"}`}>
                {m.exists ? t(locale, "installed") : t(locale, "missing")}
              </span>
            </div>
            <div className="page-subtitle">
              {m.category} · <code>{m.rel_path}</code>
            </div>
            <div className="telemetry-v">{m.exists ? formatBytes(m.size_bytes) : "—"}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
