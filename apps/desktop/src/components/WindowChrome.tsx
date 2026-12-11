import { Minus, Square, X } from "lucide-react";
import {
  closeWindow,
  HostOS,
  isTauriEnv,
  minimizeWindow,
  startDragWindow,
  toggleMaximizeWindow,
} from "../lib/platform";

export function WindowChrome({ os }: { os: HostOS }) {
  const showWinControls = isTauriEnv() && os !== "macos";

  return (
    <>
      <div
        className="window-drag-strip"
        data-tauri-drag-region
        onMouseDown={(e) => {
          if (e.button === 0 && e.detail === 1) {
            void startDragWindow();
          }
        }}
        onDoubleClick={() => void toggleMaximizeWindow()}
      />
      {showWinControls && (
        <div className="window-controls">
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
    </>
  );
}
