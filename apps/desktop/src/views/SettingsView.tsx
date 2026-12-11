import { useEffect, useState } from "react";
import { Play, RefreshCw, Server, Square, Terminal } from "lucide-react";
import { Locale, t } from "../lib/i18n";
import {
  BackendState,
  getBackendLogs,
  getBackendState,
  isTauriEnv,
  startBackend,
  stopBackend,
} from "../lib/platform";

export interface LauncherConfig {
  pythonPath: string;
  scriptPath: string;
  enginePath: string;
  workDir: string;
  imagePath: string;
}

interface SettingsViewProps {
  locale: Locale;
  endpoint: string;
  onChangeEndpoint: (ep: string) => void;
  modelRoot: string;
  launcher: LauncherConfig;
  onChangeLauncher: (cfg: LauncherConfig) => void;
}

export function SettingsView({
  locale,
  endpoint,
  onChangeEndpoint,
  modelRoot,
  launcher,
  onChangeLauncher,
}: SettingsViewProps) {
  const [draftEndpoint, setDraftEndpoint] = useState(endpoint);
  const [backendState, setBackendState] = useState<BackendState>({
    running: false,
    endpoint,
    pid: null,
  });
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  async function refreshState() {
    if (!isTauriEnv()) return;
    const [st, lg] = await Promise.all([getBackendState(), getBackendLogs()]);
    setBackendState(st);
    setLogs(lg);
  }

  useEffect(() => {
    void refreshState();
  }, []);

  async function handleStart() {
    setError(null);
    try {
      const st = await startBackend({
        python_path: launcher.pythonPath,
        script_path: launcher.scriptPath,
        engine_path: launcher.enginePath,
        model_root: modelRoot,
        image_path: launcher.imagePath,
        work_dir: launcher.workDir,
      });
      setBackendState(st);
      onChangeEndpoint(st.endpoint);
      setDraftEndpoint(st.endpoint);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleStop() {
    await stopBackend();
    await refreshState();
  }

  return (
    <div className="page-scroll-container lc-scroll">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t(locale, "settingsTitle")}</h1>
          <p className="page-subtitle">{t(locale, "settingsSubtitle")}</p>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 14, marginTop: 14, maxWidth: 820 }}>
        {/* Endpoint Card */}
        <div className="lc-card">
          <div className="lc-card-header">
            <h2 className="lc-card-title">
              <Server size={16} />
              <span>{t(locale, "endpointLabel")}</span>
            </h2>
          </div>

          <div style={{ display: "flex", gap: 8 }}>
            <input
              className="lc-input"
              placeholder="http://127.0.0.1:8894"
              value={draftEndpoint}
              onChange={(e) => setDraftEndpoint(e.target.value)}
            />
            <button
              type="button"
              className="lc-btn-primary"
              onClick={() => onChangeEndpoint(draftEndpoint.trim())}
            >
              {t(locale, "saveAndConnect")}
            </button>
          </div>
        </div>

        {/* Local Backend Launcher */}
        <div className="lc-card">
          <div className="lc-card-header">
            <h2 className="lc-card-title">{t(locale, "localLauncherTitle")}</h2>
            {backendState.running && (
              <span className="lc-badge success">PID {backendState.pid}</span>
            )}
          </div>

          <div className="lc-field">
            <label className="lc-label">{t(locale, "pythonPath")}</label>
            <input
              className="lc-input"
              value={launcher.pythonPath}
              onChange={(e) => onChangeLauncher({ ...launcher, pythonPath: e.target.value })}
            />
          </div>

          <div className="lc-field">
            <label className="lc-label">{t(locale, "scriptPath")}</label>
            <input
              className="lc-input"
              value={launcher.scriptPath}
              onChange={(e) => onChangeLauncher({ ...launcher, scriptPath: e.target.value })}
            />
          </div>

          <div className="lc-field">
            <label className="lc-label">{t(locale, "enginePath")}</label>
            <input
              className="lc-input"
              value={launcher.enginePath}
              onChange={(e) => onChangeLauncher({ ...launcher, enginePath: e.target.value })}
            />
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div className="lc-field">
              <label className="lc-label">{t(locale, "defaultImage")}</label>
              <input
                className="lc-input"
                value={launcher.imagePath}
                onChange={(e) => onChangeLauncher({ ...launcher, imagePath: e.target.value })}
              />
            </div>
            <div className="lc-field">
              <label className="lc-label">{t(locale, "workDir")}</label>
              <input
                className="lc-input"
                value={launcher.workDir}
                onChange={(e) => onChangeLauncher({ ...launcher, workDir: e.target.value })}
              />
            </div>
          </div>

          {error && (
            <div className="lc-badge danger" style={{ borderRadius: 8, padding: "8px 10px" }}>
              {error}
            </div>
          )}

          <div style={{ display: "flex", gap: 8 }}>
            <button
              type="button"
              className="lc-btn-primary"
              disabled={!isTauriEnv() || backendState.running}
              onClick={() => void handleStart()}
            >
              <Play size={14} />
              <span>{t(locale, "startService")}</span>
            </button>
            <button
              type="button"
              className="lc-btn-danger"
              disabled={!isTauriEnv() || !backendState.running}
              onClick={() => void handleStop()}
            >
              <Square size={14} />
              <span>{t(locale, "stopService")}</span>
            </button>
          </div>
        </div>

        {/* Logs */}
        <div className="lc-card">
          <div className="lc-card-header">
            <h2 className="lc-card-title">
              <Terminal size={16} />
              <span>{t(locale, "logsTitle")}</span>
            </h2>
            <button
              type="button"
              className="lc-btn-secondary"
              disabled={!isTauriEnv()}
              onClick={() => void refreshState()}
            >
              <RefreshCw size={14} />
              <span>{t(locale, "refreshLogs")}</span>
            </button>
          </div>
          <div className="mono-log-box">
            {logs.length > 0 ? logs.join("\n") : "No logs captured yet."}
          </div>
        </div>
      </div>
    </div>
  );
}
