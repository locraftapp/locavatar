import { useCallback, useEffect, useMemo, useState } from "react";
import { Minus, Moon, Settings, Square, Sun, X } from "lucide-react";
import { SettingsModal } from "./components/SettingsModal";
import { LogoMark } from "./design/LogoMark";
import { fetchStatus, LlmModelConfig, ServerStatus, switchVoice, VoiceEntry } from "./lib/api";
import { Locale } from "./lib/i18n";
import {
  closeWindow,
  getDefaultPaths,
  getPlatformInfo,
  isTauriEnv,
  minimizeWindow,
  mossListVoices,
  MossVoiceCatalog,
  PlatformInfo,
  startDragWindow,
  toggleMaximizeWindow,
} from "./lib/platform";
import { LiveWorkspace } from "./views/LiveWorkspace";
import { LauncherConfig } from "./views/SettingsView";

const DEFAULT_LAUNCHER: LauncherConfig = {
  enginePath: "build-sm75/vidu_generate",
  workDir: ".locavatar-work",
  imagePath: "assets/portrait.png",
};

const LEGACY_LINUX_MODEL_ROOT = "/data3/tangyuan/locraft/models";

export function App() {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [locale, setLocale] = useState<Locale>(() => {
    return (localStorage.getItem("locavatar.locale") as Locale) || "zh";
  });
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    return (localStorage.getItem("locavatar.theme.v2") as "light" | "dark") || "light";
  });
  const [endpoint, setEndpoint] = useState<string>(() => {
    return (
      localStorage.getItem("locavatar.endpoint") ??
      (isTauriEnv() ? "http://127.0.0.1:8894" : "")
    );
  });
  const [modelRoot, setModelRoot] = useState<string>(() => {
    return localStorage.getItem("locavatar.modelRoot") || "";
  });
  const [launcher, setLauncher] = useState<LauncherConfig>(() => {
    try {
      const saved = localStorage.getItem("locavatar.launcher");
      return saved ? { ...DEFAULT_LAUNCHER, ...JSON.parse(saved) } : DEFAULT_LAUNCHER;
    } catch {
      return DEFAULT_LAUNCHER;
    }
  });
  const [llmModels, setLlmModels] = useState<LlmModelConfig[]>(() => {
    try {
      const saved = localStorage.getItem("locavatar.llmModels");
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });
  const [selectedLlmId, setSelectedLlmId] = useState<string>(() => {
    return localStorage.getItem("locavatar.selectedLlmId") || "";
  });

  const [platform, setPlatform] = useState<PlatformInfo>({
    os: "windows",
    arch: "x86_64",
    gpu_summary: "Detecting...",
    recommended_backend: "Local",
  });
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [online, setOnline] = useState(false);

  const [mossCatalog, setMossCatalog] = useState<MossVoiceCatalog | null>(null);
  const [activeVoice, setActiveVoice] = useState<string>(() => {
    return localStorage.getItem("locavatar.voice") || "";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("locavatar.theme.v2", theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem("locavatar.locale", locale);
  }, [locale]);

  useEffect(() => {
    localStorage.setItem("locavatar.endpoint", endpoint);
  }, [endpoint]);

  useEffect(() => {
    if (modelRoot) {
      localStorage.setItem("locavatar.modelRoot", modelRoot);
    }
  }, [modelRoot]);

  useEffect(() => {
    localStorage.setItem("locavatar.launcher", JSON.stringify(launcher));
  }, [launcher]);

  useEffect(() => {
    localStorage.setItem("locavatar.llmModels", JSON.stringify(llmModels));
  }, [llmModels]);

  useEffect(() => {
    localStorage.setItem("locavatar.selectedLlmId", selectedLlmId);
  }, [selectedLlmId]);

  useEffect(() => {
    if (activeVoice) {
      localStorage.setItem("locavatar.voice", activeVoice);
    }
  }, [activeVoice]);

  useEffect(() => {
    void getPlatformInfo().then(setPlatform);
    void getDefaultPaths().then((defaults) => {
      if (!defaults) return;
      setModelRoot((cur) => {
        if (!cur || cur === LEGACY_LINUX_MODEL_ROOT) {
          return defaults.model_root;
        }
        return cur;
      });
      setLauncher((cur) => ({
        enginePath:
          !cur.enginePath || cur.enginePath === DEFAULT_LAUNCHER.enginePath
            ? defaults.engine_path
            : cur.enginePath,
        workDir:
          !cur.workDir || cur.workDir === DEFAULT_LAUNCHER.workDir
            ? defaults.work_dir
            : cur.workDir,
        imagePath:
          !cur.imagePath || cur.imagePath === DEFAULT_LAUNCHER.imagePath
            ? defaults.image_path
            : cur.imagePath,
      }));
    });
  }, []);

  const refreshLocalVoices = useCallback(async () => {
    if (!isTauriEnv() || !modelRoot.trim()) return;
    try {
      const cat = await mossListVoices(modelRoot.trim(), launcher.workDir);
      setMossCatalog(cat);
      if (cat.voices.length > 0) {
        setActiveVoice((prev) => {
          if (prev && cat.voices.some((v) => v.id === prev)) return prev;
          return cat.default_voice || cat.voices[0].id;
        });
      }
    } catch {
      // ignore
    }
  }, [modelRoot, launcher.workDir]);

  useEffect(() => {
    void refreshLocalVoices();
  }, [refreshLocalVoices]);

  const refreshStatus = useCallback(async () => {
    try {
      const st = await fetchStatus(endpoint);
      setStatus(st);
      setOnline(true);
      if (st.voice && !activeVoice) {
        setActiveVoice(st.voice);
      }
    } catch {
      setOnline(false);
    }
  }, [endpoint, activeVoice]);

  useEffect(() => {
    void refreshStatus();
    const timer = window.setInterval(() => {
      void refreshStatus();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  const voices: VoiceEntry[] = useMemo(() => {
    const localList = mossCatalog?.voices ?? [];
    const serverList = status?.voices ?? [];
    if (localList.length === 0) return serverList;
    if (serverList.length === 0) return localList;
    const merged = [...localList];
    const seen = new Set(localList.map((v) => v.id));
    for (const sv of serverList) {
      if (!seen.has(sv.id)) {
        merged.push(sv);
        seen.add(sv.id);
      }
    }
    return merged;
  }, [mossCatalog?.voices, status?.voices]);

  const effectiveVoice = activeVoice || status?.voice || voices[0]?.id || "";
  const mossReady = isTauriEnv() ? Boolean(mossCatalog?.ready) : online;

  const handleSelectVoice = useCallback(
    async (voiceId: string) => {
      setActiveVoice(voiceId);
      if (online) {
        await switchVoice(endpoint, voiceId);
        void refreshStatus();
      }
    },
    [online, endpoint, refreshStatus]
  );

  const showWinControls = isTauriEnv() && platform.os !== "macos";
  const chipState = !online
    ? "idle"
    : status?.phase === "error"
      ? "error"
      : status?.phase === "ready"
        ? "live"
        : "busy";
  const chipText = !online
    ? locale === "zh"
      ? "本地待命"
      : "Standby"
    : status?.phase === "ready"
      ? locale === "zh"
        ? "等待开始对话"
        : "Ready"
      : status?.phase || (locale === "zh" ? "准备中" : "Busy");

  return (
    <div className="demo-shell">
      {/* Minimal Web-Demo-style Top Bar (doubles as Tauri frameless title bar) */}
      <header
        className="live-bar"
        data-tauri-drag-region
        onMouseDown={(e) => {
          const target = e.target as HTMLElement;
          if (e.button === 0 && e.detail === 1 && !target.closest("button, select, input")) {
            void startDragWindow();
          }
        }}
        onDoubleClick={(e) => {
          const target = e.target as HTMLElement;
          if (!target.closest("button, select, input")) {
            void toggleMaximizeWindow();
          }
        }}
      >
        <span className="brand">
          <LogoMark size={22} />
          <b>LocAvatar</b>
        </span>
        <span className="divider" />
        <span className="page">{locale === "zh" ? "实时语音数字人" : "Live Voice Avatar"}</span>

        <span className="spacer" />

        <div className="demo-segmented lang-switch" role="group" aria-label="UI language">
          <button
            type="button"
            aria-pressed={locale === "zh"}
            onClick={() => setLocale("zh")}
          >
            中文
          </button>
          <button
            type="button"
            aria-pressed={locale === "en"}
            onClick={() => setLocale("en")}
          >
            EN
          </button>
        </div>

        <button
          type="button"
          className="bar-icon-btn"
          title={theme === "dark" ? "Light mode" : "Dark mode"}
          onClick={() => setTheme((th) => (th === "dark" ? "light" : "dark"))}
        >
          {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
        </button>

        <button
          type="button"
          className={`bar-icon-btn ${settingsOpen ? "active" : ""}`}
          title={locale === "zh" ? "设置（模型管理 / LLM / 音色库 / 引擎）" : "Settings"}
          aria-label={locale === "zh" ? "设置" : "Settings"}
          onClick={() => setSettingsOpen(true)}
        >
          <Settings size={16} />
        </button>

        <span className="bar-chip" data-state={chipState}>
          {chipText}
        </span>

        {showWinControls && (
          <div className="bar-win-controls">
            <button
              type="button"
              className="window-ctrl-btn"
              aria-label="Minimize"
              onClick={() => void minimizeWindow()}
            >
              <Minus size={12} strokeWidth={1.6} />
            </button>
            <button
              type="button"
              className="window-ctrl-btn"
              aria-label="Maximize"
              onClick={() => void toggleMaximizeWindow()}
            >
              <Square size={10} strokeWidth={1.6} />
            </button>
            <button
              type="button"
              className="window-ctrl-btn close"
              aria-label="Close"
              onClick={() => void closeWindow()}
            >
              <X size={13} strokeWidth={1.6} />
            </button>
          </div>
        )}
      </header>

      {/* Main Live Avatar Workspace */}
      <main className="demo-main">
        <LiveWorkspace
          endpoint={endpoint}
          modelRoot={modelRoot}
          workDir={launcher.workDir}
          defaultImagePath={launcher.imagePath}
          locale={locale}
          status={status}
          online={online}
          voices={voices}
          activeVoice={effectiveVoice}
          mossReady={mossReady}
          llmModels={llmModels}
          selectedLlmId={selectedLlmId}
          onSelectLlmId={setSelectedLlmId}
          onSelectVoice={handleSelectVoice}
          onRefreshVoices={() => void refreshLocalVoices()}
          onRefreshStatus={() => void refreshStatus()}
        />
      </main>

      {/* Settings Modal: Models / LLM APIs / Voices / Engine */}
      {settingsOpen && (
        <SettingsModal
          locale={locale}
          endpoint={endpoint}
          onChangeEndpoint={setEndpoint}
          modelRoot={modelRoot}
          onChangeModelRoot={setModelRoot}
          launcher={launcher}
          onChangeLauncher={setLauncher}
          llmModels={llmModels}
          onChangeLlmModels={setLlmModels}
          selectedLlmId={selectedLlmId}
          onSelectLlmId={setSelectedLlmId}
          voices={voices}
          activeVoice={effectiveVoice}
          mossReady={mossReady}
          mossError={mossCatalog?.error ?? null}
          onSelectVoice={handleSelectVoice}
          onRefreshVoices={() => void refreshLocalVoices()}
          platform={platform}
          onClose={() => setSettingsOpen(false)}
        />
      )}
    </div>
  );
}
