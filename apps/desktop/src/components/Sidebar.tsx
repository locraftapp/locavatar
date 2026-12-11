import { Box, Languages, Mic2, Moon, Settings, Sun, Video } from "lucide-react";
import { LogoMark } from "../design/LogoMark";
import { Locale, t } from "../lib/i18n";
import { PlatformInfo } from "../lib/platform";

export type NavRoute = "live" | "voices" | "models" | "settings";

interface SidebarProps {
  route: NavRoute;
  onNavigate: (r: NavRoute) => void;
  locale: Locale;
  onToggleLocale: () => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  online: boolean;
  platform: PlatformInfo;
  voiceCount: number;
}

export function Sidebar({
  route,
  onNavigate,
  locale,
  onToggleLocale,
  theme,
  onToggleTheme,
  online,
  platform,
  voiceCount,
}: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <LogoMark size={30} />
        <span className="sidebar-brand-title">{t(locale, "appTitle")}</span>
        <span className="sidebar-brand-tag">{t(locale, "desktopBadge")}</span>
      </div>

      <nav className="sidebar-nav">
        <button
          type="button"
          className={`nav-item ${route === "live" ? "active" : ""}`}
          onClick={() => onNavigate("live")}
        >
          <Video size={16} />
          <span>{t(locale, "navLive")}</span>
        </button>

        <button
          type="button"
          className={`nav-item ${route === "voices" ? "active" : ""}`}
          onClick={() => onNavigate("voices")}
        >
          <Mic2 size={16} />
          <span>{t(locale, "navVoices")}</span>
          {voiceCount > 0 && <span className="nav-item-badge">{voiceCount}</span>}
        </button>

        <div className="sidebar-divider" />

        <button
          type="button"
          className={`nav-item ${route === "models" ? "active" : ""}`}
          onClick={() => onNavigate("models")}
        >
          <Box size={16} />
          <span>{t(locale, "navModels")}</span>
        </button>

        <button
          type="button"
          className={`nav-item ${route === "settings" ? "active" : ""}`}
          onClick={() => onNavigate("settings")}
        >
          <Settings size={16} />
          <span>{t(locale, "navSettings")}</span>
        </button>
      </nav>

      <div className="sidebar-footer">
        <div className="sidebar-footer-row">
          <button
            type="button"
            className="lc-icon-btn"
            title={theme === "dark" ? t(locale, "themeLight") : t(locale, "themeDark")}
            onClick={onToggleTheme}
          >
            {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
          </button>

          <button
            type="button"
            className="lc-btn-secondary"
            style={{ padding: "5px 10px", fontSize: "12px" }}
            onClick={onToggleLocale}
          >
            <Languages size={14} />
            <span>{locale === "zh" ? "EN" : "中文"}</span>
          </button>
        </div>

        <div className="hardware-pill">
          <div className="hardware-pill-top">
            <span className={`status-dot ${online ? "success" : "warning"}`} />
            <span>{online ? t(locale, "connected") : t(locale, "disconnected")}</span>
          </div>
          <div className="hardware-pill-sub" title={platform.gpu_summary}>
            {platform.os.toUpperCase()} · {platform.gpu_summary}
          </div>
        </div>
      </div>
    </aside>
  );
}
