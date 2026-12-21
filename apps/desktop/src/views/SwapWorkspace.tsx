import type { SettingsTab } from "../components/SettingsModal";
import { Locale } from "../lib/i18n";
import { LiveVideoEditWorkspace } from "./LiveVideoEditWorkspace";

interface SwapWorkspaceProps {
  endpoint: string;
  locale: Locale;
  onOpenSettings?: (tab?: SettingsTab) => void;
}

export function SwapWorkspace({ endpoint, locale, onOpenSettings }: SwapWorkspaceProps) {
  return (
    <LiveVideoEditWorkspace
      mode="swap"
      endpoint={endpoint}
      locale={locale}
      onOpenSettings={onOpenSettings}
    />
  );
}
