export type VideoEditMode = "tryon" | "swap";
export type VsrOption = "off" | "nanovsr-2x" | "nanovsr-4x";

export interface ResolutionSpec {
  key: string;
  width: number;
  height: number;
  label_zh: string;
  label_en: string;
}

export interface DefaultModelSpec {
  id: string;
  name: string;
  subtitle_zh: string;
  subtitle_en: string;
}

export const DEFAULT_VIDEO_EDIT_MODELS: Record<VideoEditMode, DefaultModelSpec[]> = {
  tryon: [
    {
      id: "wearact-480p",
      name: "WearAct-480p (FP8 + LightVAE)",
      subtitle_zh: "实时视频虚拟换衣引擎（支持 MLX / CUDA / ROCm）",
      subtitle_en: "Real-time video virtual try-on engine (MLX / CUDA / ROCm)",
    },
  ],
  swap: [
    {
      id: "loxi-edit-fp8",
      name: "Loxi-Edit (FP8 + SageAttn INT8)",
      subtitle_zh: "零提示词实时视频换人引擎（支持 MLX / CUDA / ROCm）",
      subtitle_en: "Zero-prompt real-time video character swap engine (MLX / CUDA / ROCm)",
    },
  ],
};

export const TRYON_RESOLUTIONS: ResolutionSpec[] = [
  {
    key: "480x832",
    width: 480,
    height: 832,
    label_zh: "480 × 832（原生 480p · 推荐）",
    label_en: "480 × 832 (Native 480p · Recommended)",
  },
  {
    key: "384x672",
    width: 384,
    height: 672,
    label_zh: "384 × 672（高帧率）",
    label_en: "384 × 672 (High FPS)",
  },
  {
    key: "320x576",
    width: 320,
    height: 576,
    label_zh: "320 × 576（极速轻量）",
    label_en: "320 × 576 (Fast Lightweight)",
  },
];

export const SWAP_RESOLUTIONS: ResolutionSpec[] = [
  {
    key: "480p_rt",
    width: 480,
    height: 832,
    label_zh: "480 × 832（24 FPS 实时 · 384→480 FullDec+CAS）",
    label_en: "480 × 832 (24 FPS Real-Time · 384→480 FullDec+CAS)",
  },
  {
    key: "480p_light",
    width: 480,
    height: 832,
    label_zh: "480 × 832（原生 480p · Light 24 通道）",
    label_en: "480 × 832 (Native 480p · Light 24-ch)",
  },
  {
    key: "384x672",
    width: 384,
    height: 672,
    label_zh: "384 × 672（24 FPS 原生）",
    label_en: "384 × 672 (24 FPS Native)",
  },
  {
    key: "480x832",
    width: 480,
    height: 832,
    label_zh: "480 × 832（15.5 FPS 原生 480p）",
    label_en: "480 × 832 (15.5 FPS Native 480p)",
  },
  {
    key: "320x576",
    width: 320,
    height: 576,
    label_zh: "320 × 576（34 FPS 极速）",
    label_en: "320 × 576 (34 FPS Fast)",
  },
];

export function resolutionsForMode(mode: VideoEditMode): ResolutionSpec[] {
  return mode === "tryon" ? TRYON_RESOLUTIONS : SWAP_RESOLUTIONS;
}

export function vsrScaleFactor(vsr: VsrOption): number {
  if (vsr === "nanovsr-2x") return 2;
  if (vsr === "nanovsr-4x") return 4;
  return 1;
}

export function resolveOutputDimensions(
  mode: VideoEditMode,
  resolutionKey: string,
  vsr: VsrOption
): { baseWidth: number; baseHeight: number; outputWidth: number; outputHeight: number; scale: number } {
  const list = resolutionsForMode(mode);
  const found = list.find((item) => item.key === resolutionKey) ?? list[0];
  const scale = vsrScaleFactor(vsr);
  return {
    baseWidth: found.width,
    baseHeight: found.height,
    outputWidth: found.width * scale,
    outputHeight: found.height * scale,
    scale,
  };
}

export function resolveMediaAssetUrl(endpoint: string, url: string): string {
  const trimmed = url.trim();
  if (!trimmed) return "";
  if (/^(https?:|blob:|data:)/i.test(trimmed)) return trimmed;
  const clean = endpoint.trim().replace(/\/+$/, "");
  if (!clean) return trimmed;
  return trimmed.startsWith("/") ? `${clean}${trimmed}` : `${clean}/${trimmed}`;
}
