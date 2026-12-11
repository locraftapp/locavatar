// Copied verbatim from locraft-app-macos docs/ui-replication/code/ (branch m5pro-dev).
// Locraft "folded L" mark. Geometry is a 1:1 copy of
// Packages/LocraftKit/Sources/LocraftDesign/FoldedL.swift (512 x 512, y down).
// size <= 32 draws the compact silhouette without the fold, like the macOS LogoMark.
// Colors follow the theme through --lc-logo-front / --lc-logo-fold (tokens.css).

import { useId } from "react";

const SILHOUETTE =
  "M96 414L96 180Q96 168 106 159L205 84Q211 80 219 80L224 80Q232 80 232 88L232 304L393 304" +
  "Q403 304 409 311L448 354Q455 362 448 370L403 417Q397 424 386 424L106 424Q96 424 96 414Z";
const SILHOUETTE_COMPACT = "M96 180L216 80L232 80L232 304L400 304L452 362L394 424L96 424Z";
const FOLD = "M96 424L232 304L460 304L460 440L80 440Z";

export function LogoMark({ size = 34 }: { size?: number }) {
  const clip = useId();
  const compact = size <= 32;
  return (
    <svg width={size} height={size} viewBox="0 0 512 512" aria-hidden="true">
      {compact ? (
        <path d={SILHOUETTE_COMPACT} fill="var(--lc-logo-front)" />
      ) : (
        <>
          <defs>
            <clipPath id={clip}>
              <path d={SILHOUETTE} />
            </clipPath>
          </defs>
          <path d={SILHOUETTE} fill="var(--lc-logo-front)" />
          <path d={FOLD} fill="var(--lc-logo-fold)" clipPath={`url(#${clip})`} />
        </>
      )}
    </svg>
  );
}
