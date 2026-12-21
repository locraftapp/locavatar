import type { SettingsTab } from "../components/SettingsModal";
import { Locale } from "../lib/i18n";
import { LiveVideoEditWorkspace } from "./LiveVideoEditWorkspace";

interface TryOnWorkspaceProps {
  endpoint: string;
  locale: Locale;
  onOpenSettings?: (tab?: SettingsTab) => void;
}

export function TryOnWorkspace({ endpoint, locale, onOpenSettings }: TryOnWorkspaceProps) {
  return (
    <LiveVideoEditWorkspace
      mode="tryon"
      endpoint={endpoint}
      locale={locale}
      onOpenSettings={onOpenSettings}
    />
  );
}
