import { useCallback, useEffect, useState } from "react";
import { NavRoute, Sidebar } from "./components/Sidebar";
import { WindowChrome } from "./components/WindowChrome";
import { fetchStatus, LlmModelConfig, ServerStatus } from "./lib/api";
import { Locale } from "./lib/i18n";
import { getPlatformInfo, isTauriEnv, PlatformInfo } from "./lib/platform";
import { LiveWorkspace } from "./views/LiveWorkspace";
import { ModelsView } from "./views/ModelsView";
import { LauncherConfig, SettingsView } from "./views/SettingsView";
import { VoicesView } from "./views/VoicesView";

const DEFAULT_LAUNCHER: LauncherConfig = {
  pythonPath: "python3",
  scriptPath: "apps/web/server/vidu_live.py",
  enginePath: "build-sm75/vidu_generate",
  workDir: ".locavatar-work",
  imagePath: "assets/portrait.png",
};

export function App() {
  const [route, setRoute] = useState<NavRoute>("live");
  const [locale, setLocale] = useState<Locale>(() => {
    return (localStorage.getItem("locavatar.locale") as Locale) || "zh";
  });
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    return (localStorage.getItem("locavatar.theme") as "light" | "dark") || "dark";
  });
  const [endpoint, setEndpoint] = useState<string>(() => {
    return (
      localStorage.getItem("locavatar.endpoint") ??
      (isTauriEnv() ? "http://127.0.0.1:8894" : "")
    );
  });
  const [modelRoot, setModelRoot] = useState<string>(() => {
    return localStorage.getItem("locavatar.modelRoot") || "/data3/tangyuan/locraft/models";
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

  const [platform, setPlatform] = useState<PlatformInfo>({
    os: "linux",
    arch: "x86_64",
    gpu_summary: "Detecting...",
    recommended_backend: "Local",
  });
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [online, setOnline] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("locavatar.theme", theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem("locavatar.locale", locale);
  }, [locale]);

  useEffect(() => {
    localStorage.setItem("locavatar.endpoint", endpoint);
  }, [endpoint]);

  useEffect(() => {
    localStorage.setItem("locavatar.modelRoot", modelRoot);
  }, [modelRoot]);

  useEffect(() => {
    localStorage.setItem("locavatar.launcher", JSON.stringify(launcher));
  }, [launcher]);

  useEffect(() => {
    localStorage.setItem("locavatar.llmModels", JSON.stringify(llmModels));
  }, [llmModels]);

  useEffect(() => {
    void getPlatformInfo().then(setPlatform);
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const st = await fetchStatus(endpoint);
      setStatus(st);
      setOnline(true);
    } catch {
      setOnline(false);
    }
  }, [endpoint]);

  useEffect(() => {
    void refreshStatus();
    const timer = window.setInterval(() => {
      void refreshStatus();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  return (
    <div className="app-shell">
      <WindowChrome os={platform.os} />

      <Sidebar
        route={route}
        onNavigate={setRoute}
        locale={locale}
        onToggleLocale={() => setLocale((l) => (l === "zh" ? "en" : "zh"))}
        theme={theme}
        onToggleTheme={() => setTheme((th) => (th === "dark" ? "light" : "dark"))}
        online={online}
        platform={platform}
        voiceCount={status?.voices?.length ?? 0}
      />

      <main className="main-area">
        {route === "live" && (
          <LiveWorkspace
            endpoint={endpoint}
            locale={locale}
            status={status}
            online={online}
            llmModels={llmModels}
            onChangeLlmModels={setLlmModels}
            onRefreshStatus={() => void refreshStatus()}
          />
        )}

        {route === "voices" && (
          <VoicesView
            endpoint={endpoint}
            locale={locale}
            status={status}
            online={online}
            onRefreshStatus={() => void refreshStatus()}
          />
        )}

        {route === "models" && (
          <ModelsView
            locale={locale}
            modelRoot={modelRoot}
            onChangeModelRoot={setModelRoot}
          />
        )}

        {route === "settings" && (
          <SettingsView
            locale={locale}
            endpoint={endpoint}
            onChangeEndpoint={setEndpoint}
            modelRoot={modelRoot}
            launcher={launcher}
            onChangeLauncher={setLauncher}
          />
        )}
      </main>
    </div>
  );
}
