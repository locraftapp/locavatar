import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Minus, Moon, Settings, Square, Sun, X } from "lucide-react";
import { SettingsModal, type SettingsTab } from "./components/SettingsModal";
import { LogoMark } from "./design/LogoMark";
import { fetchStatus, LlmModelConfig, ServerStatus, switchVoice, VoiceEntry } from "./lib/api";
import { Locale, t } from "./lib/i18n";
import {
  closeWindow,
  getDefaultPaths,
  getPlatformInfo,
  isTauriEnv,
  minimizeWindow,
  mossListVoices,
  MossVoiceCatalog,
  PlatformInfo,
  startBackend,
  startDragWindow,
  toggleMaximizeWindow,
} from "./lib/platform";
import { StartupGate } from "./views/StartupGate";
import { LiveWorkspace } from "./views/LiveWorkspace";
import { TryOnWorkspace } from "./views/TryOnWorkspace";
import { SwapWorkspace } from "./views/SwapWorkspace";
import { LauncherConfig } from "./views/SettingsView";

type WorkspaceTab = "avatar" | "tryon" | "swap";

const DEFAULT_LAUNCHER: LauncherConfig = {
  enginePath: "build-sm75/vidu_generate",
  h3EnginePath: "",
  workDir: ".locavatar-work",
  imagePath: "assets/portrait.png",
};

const LEGACY_LINUX_MODEL_ROOT = "/data3/tangyuan/locraft/models";

export function App() {
  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>("avatar");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("models");
  const [locale, setLocale] = useState<Locale>(() => {
    return (localStorage.getItem("locavatar.locale") as Locale) || "zh";
  });
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    return (localStorage.getItem("locavatar.theme.v2") as "light" | "dark") || "light";
  });
  const [endpoint, setEndpoint] = useState<string>(() => {
    return (
      localStorage.getItem("locavatar.endpoint") ??
      (isTauriEnv() ? (import.meta.env.MODE === "nvidia" ? "http://127.0.0.1:18894" : "http://127.0.0.1:8894") : "")
    );
  });
  const [modelRoot, setModelRoot] = useState<string>(() => {
    const saved = localStorage.getItem("locavatar.modelRoot")?.trim();
    return saved && saved !== LEGACY_LINUX_MODEL_ROOT ? saved : "";
  });
  const [h3ModelRoot, setH3ModelRoot] = useState<string>(() => {
    return localStorage.getItem("locavatar.h3ModelRoot")?.trim() || "";
  });
  const [wearactModelRoot, setWearactModelRoot] = useState<string>(() => {
    return localStorage.getItem("locavatar.wearactModelRoot")?.trim() || "";
  });
  const [loxiModelRoot, setLoxiModelRoot] = useState<string>(() => {
    return localStorage.getItem("locavatar.loxiModelRoot")?.trim() || "";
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
    disk_free_bytes: 0,
    disk_total_bytes: 0,
  });
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [online, setOnline] = useState(false);
  const [requiredModelsReady, setRequiredModelsReady] = useState(false);
  const [videoAvailable, setVideoAvailable] = useState(true);
  const [startingEngine, setStartingEngine] = useState(false);
  const [engineStartError, setEngineStartError] = useState<string | null>(null);
  const [retryAttempt, setRetryAttempt] = useState(0);
  const [hwBannerDismissed, setHwBannerDismissed] = useState(false);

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
    if (modelRoot.trim()) localStorage.setItem("locavatar.modelRoot", modelRoot.trim());
    else localStorage.removeItem("locavatar.modelRoot");
  }, [modelRoot]);

  useEffect(() => {
    if (h3ModelRoot.trim()) localStorage.setItem("locavatar.h3ModelRoot", h3ModelRoot.trim());
    else localStorage.removeItem("locavatar.h3ModelRoot");
  }, [h3ModelRoot]);

  useEffect(() => {
    if (wearactModelRoot.trim()) localStorage.setItem("locavatar.wearactModelRoot", wearactModelRoot.trim());
    else localStorage.removeItem("locavatar.wearactModelRoot");
  }, [wearactModelRoot]);

  useEffect(() => {
    if (loxiModelRoot.trim()) localStorage.setItem("locavatar.loxiModelRoot", loxiModelRoot.trim());
    else localStorage.removeItem("locavatar.loxiModelRoot");
  }, [loxiModelRoot]);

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
      const stripUnc = (v?: string) => (v ? v.replace(/^\\\\\?\\/, "") : "");
      setModelRoot((cur) => {
        const clean = stripUnc(cur);
        if (!clean || clean === LEGACY_LINUX_MODEL_ROOT) {
          return defaults.model_root;
        }
        return clean;
      });
      setH3ModelRoot((cur) => stripUnc(cur) || defaults.h3_model_root);
      setWearactModelRoot((cur) => stripUnc(cur) || defaults.wearact_model_root || "");
      setLoxiModelRoot((cur) => stripUnc(cur) || defaults.loxi_model_root || "");
      setLauncher((cur) => {
        const cleanEngine = stripUnc(cur.enginePath);
        const cleanH3 = stripUnc(cur.h3EnginePath);
        const cleanWa = stripUnc(cur.wearactEnginePath);
        const cleanLx = stripUnc(cur.loxiEnginePath);
        const isBundled = (p?: string) => !!p && /[\\/]resources[\\/](win-nvidia|win-amd|macos-mlx|engine)[\\/]/i.test(p);
        return {
          enginePath:
            isBundled(defaults.engine_path) || !cleanEngine || cleanEngine === DEFAULT_LAUNCHER.enginePath
              ? defaults.engine_path
              : cleanEngine,
          h3EnginePath:
            isBundled(defaults.h3_engine_path) || !cleanH3.trim()
              ? defaults.h3_engine_path
              : cleanH3,
          wearactEnginePath:
            isBundled(defaults.wearact_engine_path) || !cleanWa.trim()
              ? (defaults.wearact_engine_path || "")
              : cleanWa,
          loxiEnginePath:
            isBundled(defaults.loxi_engine_path) || !cleanLx.trim()
              ? (defaults.loxi_engine_path || "")
              : cleanLx,
          workDir:
            !cur.workDir || cur.workDir === DEFAULT_LAUNCHER.workDir
              ? defaults.work_dir
              : stripUnc(cur.workDir),
          imagePath:
            !cur.imagePath || cur.imagePath === DEFAULT_LAUNCHER.imagePath
              ? defaults.image_path
              : stripUnc(cur.imagePath),
        };
      });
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

  // A foreground refresh after applying a portrait supersedes an older poll.
  const statusRequest = useRef(0);
  const refreshStatus = useCallback(async () => {
    const ticket = ++statusRequest.current;
    try {
      const st = await fetchStatus(endpoint);
      if (ticket !== statusRequest.current) return;
      setStatus(st);
      setOnline(true);
      if (st.voice) setActiveVoice((current) => current || st.voice || "");
    } catch {
      if (ticket === statusRequest.current) setOnline(false);
    }
  }, [endpoint]);

  useEffect(() => {
    // Serialise periodic polls so a slow but healthy backend isn't starved.
    let active = true;
    let timer: number | undefined;
    async function poll() {
      await refreshStatus();
      if (active) timer = window.setTimeout(poll, 3000);
    }
    void poll();
    return () => {
      active = false;
      ++statusRequest.current;
      window.clearTimeout(timer);
    };
  }, [refreshStatus]);

  // The backend lives on localhost and is owned by this app, so start it once
  // the model root is known instead of making the user click through Settings.
  const autoStarted = useRef(false);
  const forceRetry = useRef(false);
  useEffect(() => {
    if (!isTauriEnv() || autoStarted.current || !requiredModelsReady || !modelRoot.trim()) return;
    if (online && !forceRetry.current) return;
    autoStarted.current = true;
    forceRetry.current = false;
    setStartingEngine(true);
    setEngineStartError(null);
    void getDefaultPaths()
      .then((defaults) =>
        startBackend({
          // Prefer a user-selected worker, but upgrade the legacy auto-saved defaults.
          engine_path: !launcher.enginePath || launcher.enginePath === DEFAULT_LAUNCHER.enginePath ||
            /[\\/]build[\\/]vidu_generate\.exe$/i.test(launcher.enginePath)
              ? defaults?.engine_path ?? launcher.enginePath
              : launcher.enginePath,
          h3_engine_path: launcher.h3EnginePath?.trim() || defaults?.h3_engine_path || undefined,
          wearact_engine_path: launcher.wearactEnginePath?.trim() || defaults?.wearact_engine_path || undefined,
          loxi_engine_path: launcher.loxiEnginePath?.trim() || defaults?.loxi_engine_path || undefined,
          model_root: modelRoot.trim(),
          h3_model_root: h3ModelRoot.trim() || defaults?.h3_model_root || undefined,
          wearact_model_root: wearactModelRoot.trim() || defaults?.wearact_model_root || undefined,
          loxi_model_root: loxiModelRoot.trim() || defaults?.loxi_model_root || undefined,
          // Absolute paths: the raw defaults are relative to the repo root and
          // do not resolve once the app runs from another working directory.
          image_path: defaults?.image_path ?? launcher.imagePath,
          work_dir: launcher.workDir.trim() && launcher.workDir !== DEFAULT_LAUNCHER.workDir
            ? launcher.workDir
            : defaults?.work_dir ?? launcher.workDir,
        }),
      )
      .then((st) => setEndpoint(st.endpoint))
      .catch((e: unknown) => {
        setEngineStartError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => setStartingEngine(false));
  }, [online, modelRoot, launcher, requiredModelsReady, retryAttempt]);

  function retryLocalEngine() {
    if (!requiredModelsReady || startingEngine) return;
    autoStarted.current = false;
    forceRetry.current = true;
    setRetryAttempt((attempt) => attempt + 1);
  }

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
  const zh = locale === "zh";
  const engineError = (online && status?.phase === "error") || (!online && Boolean(engineStartError));
  const ready = online && status?.phase === "ready";
  const preparing = startingEngine || (online && !ready) ||
    (requiredModelsReady && autoStarted.current && !online);
  const chipState = engineError ? "error" : ready ? "live" : preparing ? "busy" : "idle";
  const chipText = engineError
    ? (zh ? "引擎启动失败" : "Engine failed")
    : ready
      ? videoAvailable ? (zh ? "可以对话" : "Ready to chat") : (zh ? "语音可用 · 无视频引擎" : "Audio only · no video engine")
      : preparing
        ? (zh ? "正在准备引擎" : "Preparing engine")
        : (zh ? "本地待命" : "Standby");

  return (
    <StartupGate locale={locale} modelRoot={modelRoot} onRequiredModelsReady={setRequiredModelsReady} onVideoEngineAvailable={setVideoAvailable}>
    <div className="demo-shell">
      {/* Minimal Web-Demo-style Top Bar (doubles as Tauri frameless title bar) */}
      <header
        className={`live-bar${isTauriEnv() && platform.os === "macos" ? " is-macos" : ""}`}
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
        <nav
          className="demo-segmented mode-switch"
          role="tablist"
          aria-label={zh ? "功能切换" : "Workspace mode"}
        >
          <button
            type="button"
            role="tab"
            data-nav-tab="avatar"
            aria-selected={workspaceTab === "avatar"}
            aria-pressed={workspaceTab === "avatar"}
            onClick={() => setWorkspaceTab("avatar")}
          >
            {t(locale, "navLive")}
          </button>
          <button
            type="button"
            role="tab"
            data-nav-tab="tryon"
            aria-selected={workspaceTab === "tryon"}
            aria-pressed={workspaceTab === "tryon"}
            onClick={() => setWorkspaceTab("tryon")}
          >
            {t(locale, "navTryOn")}
          </button>
          <button
            type="button"
            role="tab"
            data-nav-tab="swap"
            aria-selected={workspaceTab === "swap"}
            aria-pressed={workspaceTab === "swap"}
            onClick={() => setWorkspaceTab("swap")}
          >
            {t(locale, "navSwap")}
          </button>
        </nav>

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
          onClick={() => {
            setSettingsTab("models");
            setSettingsOpen(true);
          }}
        >
          <Settings size={16} />
        </button>

        {workspaceTab === "avatar" ? (
          <span className="bar-chip" data-state={chipState}>
            {chipText}
          </span>
        ) : workspaceTab === "tryon" ? (
          <span className="bar-chip" data-state="live">
            WearAct-480p
          </span>
        ) : (
          <span className="bar-chip" data-state="live">
            Loxi-Edit
          </span>
        )}
        {workspaceTab === "avatar" && requiredModelsReady && !startingEngine && engineError && (
          <button
            type="button"
            className="demo-btn demo-btn-quiet"
            title={engineStartError || status?.error || undefined}
            data-engine-retry
            onClick={retryLocalEngine}
          >
            {locale === "zh" ? "重试本地引擎" : "Retry local engine"}
          </button>
        )}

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

      {/* Startup AMD Hardware / VRAM Compatibility Warning Banner */}
      {!hwBannerDismissed &&
        (platform.hardware_status === "unsupported" ||
          platform.hardware_status === "limited_vram") &&
        (locale === "zh" ? platform.hardware_warning_zh : platform.hardware_warning_en) && (
          <div
            className={`hw-compat-banner ${
              platform.hardware_status === "unsupported" ? "is-danger" : "is-warn"
            }`}
            role="alert"
          >
            <AlertTriangle size={15} className="hw-compat-icon" />
            <span className="hw-compat-text">
              {locale === "zh" ? platform.hardware_warning_zh : platform.hardware_warning_en}
            </span>
            <button
              type="button"
              className="hw-compat-close"
              aria-label={locale === "zh" ? "关闭提示" : "Dismiss warning"}
              onClick={() => setHwBannerDismissed(true)}
            >
              <X size={13} />
            </button>
          </div>
        )}

      {/* Main Active Workspace */}
      <main className="demo-main">
        {workspaceTab === "avatar" ? (
          <LiveWorkspace
            endpoint={endpoint}
            modelRoot={modelRoot}
            workDir={launcher.workDir}
            defaultImagePath={launcher.imagePath}
            locale={locale}
            status={status}
            online={online}
            videoAvailable={videoAvailable}
            voices={voices}
            activeVoice={effectiveVoice}
            mossReady={mossReady}
            llmModels={llmModels}
            selectedLlmId={selectedLlmId}
            onSelectLlmId={setSelectedLlmId}
            onSelectVoice={handleSelectVoice}
            onRefreshVoices={() => void refreshLocalVoices()}
            onRefreshStatus={refreshStatus}
            onOpenSettings={(tab = "models") => {
              setSettingsTab(tab);
              setSettingsOpen(true);
            }}
          />
        ) : workspaceTab === "tryon" ? (
          <TryOnWorkspace
            endpoint={endpoint}
            locale={locale}
            onOpenSettings={(tab = "models") => {
              setSettingsTab(tab);
              setSettingsOpen(true);
            }}
          />
        ) : (
          <SwapWorkspace
            endpoint={endpoint}
            locale={locale}
            onOpenSettings={(tab = "models") => {
              setSettingsTab(tab);
              setSettingsOpen(true);
            }}
          />
        )}
      </main>

      {/* Settings Modal: Models / LLM APIs / Voices / Engine */}
      {settingsOpen && (
        <SettingsModal
          initialTab={settingsTab}
          locale={locale}
          endpoint={endpoint}
          onChangeEndpoint={setEndpoint}
          modelRoot={modelRoot}
          onChangeModelRoot={setModelRoot}
          h3ModelRoot={h3ModelRoot}
          onChangeH3ModelRoot={setH3ModelRoot}
          wearactModelRoot={wearactModelRoot}
          onChangeWearactModelRoot={setWearactModelRoot}
          loxiModelRoot={loxiModelRoot}
          onChangeLoxiModelRoot={setLoxiModelRoot}
          onModelsChanged={() => {
            void refreshStatus();
            void refreshLocalVoices();
          }}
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
          onClose={() => {
            setSettingsOpen(false);
            if (!modelRoot.trim()) {
              void getDefaultPaths().then((defaults) => {
                if (defaults) setModelRoot((current) => current.trim() || defaults.model_root);
              });
            }
          }}
        />
      )}
    </div>
    </StartupGate>
  );
}
