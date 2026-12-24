import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Box,
  ChevronDown,
  ChevronRight,
  Download,
  Film,
  FolderOpen,
  Loader2,
  Mic,
  RefreshCw,
  Sparkles,
  Trash2,
  Volume2,
  X,
} from "lucide-react";
import { Locale, t } from "../lib/i18n";
import {
  cancelH3ModelDownload,
  cancelLoxiModelDownload,
  cancelModelDownload,
  cancelWearActModelDownload,
  deleteModelComponent,
  getH3ModelStatus,
  getLoxiModelStatus,
  getModelStatus,
  getWearActModelStatus,
  inspectModelsGrouped,
  isTauriEnv,
  ModelModuleStatus,
  ModelProgress,
  ModelStatusReport,
  onH3ModelProgress,
  onH3ModelsFinished,
  onLoxiModelProgress,
  onLoxiModelsFinished,
  onModelProgress,
  onModelsFinished,
  onWearActModelProgress,
  onWearActModelsFinished,
  openPathInExplorer,
  pickFolderDialog,
  PlatformInfo,
  startH3ModelDownload,
  startLoxiModelDownload,
  startModelDownload,
  startWearActModelDownload,
} from "../lib/platform";

interface ModelsViewProps {
  locale: Locale;
  modelRoot: string;
  onChangeModelRoot: (next: string) => void;
  h3ModelRoot: string;
  onChangeH3ModelRoot: (next: string) => void;
  wearactModelRoot?: string;
  onChangeWearactModelRoot?: (next: string) => void;
  loxiModelRoot?: string;
  onChangeLoxiModelRoot?: (next: string) => void;
  platform?: PlatformInfo;
  onModelsChanged?: () => void;
  onOpenEngineSettings?: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / Math.pow(1024, idx)).toFixed(idx >= 2 ? 2 : 0)} ${units[idx]}`;
}

function formatSpeed(bps: number): string {
  if (!bps || bps <= 0) return "";
  return `${(bps / 1e6).toFixed(1)} MB/s`;
}

function moduleIcon(id: string) {
  switch (id) {
    case "video":
      return <Film size={16} />;
    case "video-edit":
      return <Sparkles size={16} />;
    case "vsr":
      return <Sparkles size={16} />;
    case "tts":
      return <Volume2 size={16} />;
    case "asr":
      return <Mic size={16} />;
    case "vad":
      return <Activity size={16} />;
    default:
      return <Box size={16} />;
  }
}

const S3_FAMILY_MANIFEST_MAP: Record<string, string> = {
  "vidu-s3": "core_video",
  nanovsr: "upscale",
  "moss-tts-nano": "audio",
  sensevoice: "voice_input",
  "silero-vad": "voice_input",
};

export function ModelsView({
  locale,
  modelRoot,
  onChangeModelRoot,
  h3ModelRoot,
  onChangeH3ModelRoot,
  wearactModelRoot = "",
  onChangeWearactModelRoot,
  loxiModelRoot = "",
  onChangeLoxiModelRoot,
  platform,
  onModelsChanged,
  onOpenEngineSettings,
}: ModelsViewProps) {
  const zh = locale === "zh";
  const [modules, setModules] = useState<ModelModuleStatus[]>([]);
  const [s3Report, setS3Report] = useState<ModelStatusReport | null>(null);
  const [h3Report, setH3Report] = useState<ModelStatusReport | null>(null);
  const [wearactReport, setWearactReport] = useState<ModelStatusReport | null>(null);
  const [loxiReport, setLoxiReport] = useState<ModelStatusReport | null>(null);
  const [activeModule, setActiveModule] = useState<string>("all");
  const [expandedFamilies, setExpandedFamilies] = useState<Record<string, boolean>>({
    "vidu-s3": true,
    "realita-h3": true,
    "wearact-480p": true,
    "loxi-edit": true,
    "moss-tts-nano": true,
    nanovsr: true,
    sensevoice: true,
    "silero-vad": true,
  });
  const [scanning, setScanning] = useState(false);

  const [downloadingKind, setDownloadingKind] = useState<"s3" | "h3" | "wearact" | "loxi" | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<ModelProgress | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);

  const scan = useCallback(
    async (root: string, h3Root: string, waRoot: string, lxRoot: string) => {
      if (!root.trim()) return;
      setScanning(true);
      try {
        const [grouped, s3, h3, wa, lx] = await Promise.all([
          inspectModelsGrouped(
            root.trim(),
            h3Root.trim() || undefined,
            waRoot.trim() || undefined,
            lxRoot.trim() || undefined,
          ),
          getModelStatus(root.trim()).catch(() => null),
          getH3ModelStatus(root.trim(), h3Root.trim() || undefined).catch(() => null),
          getWearActModelStatus(root.trim(), waRoot.trim() || undefined).catch(() => null),
          getLoxiModelStatus(root.trim(), lxRoot.trim() || undefined).catch(() => null),
        ]);
        setModules(grouped);
        setS3Report(s3);
        setH3Report(h3);
        setWearactReport(wa);
        setLoxiReport(lx);
      } finally {
        setScanning(false);
      }
    },
    [],
  );

  useEffect(() => {
    void scan(modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot);
  }, [modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot, scan]);

  useEffect(() => {
    if (!isTauriEnv()) return;
    let stopS3Prog: (() => void) | undefined;
    let stopS3Done: (() => void) | undefined;
    let stopH3Prog: (() => void) | undefined;
    let stopH3Done: (() => void) | undefined;
    let stopWaProg: (() => void) | undefined;
    let stopWaDone: (() => void) | undefined;
    let stopLxProg: (() => void) | undefined;
    let stopLxDone: (() => void) | undefined;

    void onModelProgress((p) => setDownloadProgress(p)).then((fn) => {
      stopS3Prog = fn;
    });
    void onModelsFinished((r) => {
      setDownloadingKind((cur) => (cur === "s3" ? null : cur));
      if (!r.ok && r.error && r.error !== "cancelled") {
        setActionError(r.error);
      } else if (r.ok) {
        setActionNotice(zh ? "模型下载并校验完成" : "Model download & verification complete");
      }
      void scan(modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot);
      onModelsChanged?.();
    }).then((fn) => {
      stopS3Done = fn;
    });
    void onH3ModelProgress((p) => setDownloadProgress(p)).then((fn) => {
      stopH3Prog = fn;
    });
    void onH3ModelsFinished((r) => {
      setDownloadingKind((cur) => (cur === "h3" ? null : cur));
      if (!r.ok && r.error && r.error !== "cancelled") {
        setActionError(r.error);
      } else if (r.ok) {
        setActionNotice(zh ? "Realita H3 模型下载并校验完成" : "Realita H3 model download & verification complete");
      }
      void scan(modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot);
      onModelsChanged?.();
    }).then((fn) => {
      stopH3Done = fn;
    });
    void onWearActModelProgress((p) => setDownloadProgress(p)).then((fn) => {
      stopWaProg = fn;
    });
    void onWearActModelsFinished((r) => {
      setDownloadingKind((cur) => (cur === "wearact" ? null : cur));
      if (!r.ok && r.error && r.error !== "cancelled") {
        setActionError(r.error);
      } else if (r.ok) {
        setActionNotice(zh ? "WearAct-480p 模型下载并校验完成" : "WearAct-480p model download & verification complete");
      }
      void scan(modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot);
      onModelsChanged?.();
    }).then((fn) => {
      stopWaDone = fn;
    });
    void onLoxiModelProgress((p) => setDownloadProgress(p)).then((fn) => {
      stopLxProg = fn;
    });
    void onLoxiModelsFinished((r) => {
      setDownloadingKind((cur) => (cur === "loxi" ? null : cur));
      if (!r.ok && r.error && r.error !== "cancelled") {
        setActionError(r.error);
      } else if (r.ok) {
        setActionNotice(zh ? "Loxi-Edit 模型下载并校验完成" : "Loxi-Edit model download & verification complete");
      }
      void scan(modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot);
      onModelsChanged?.();
    }).then((fn) => {
      stopLxDone = fn;
    });

    return () => {
      stopS3Prog?.();
      stopS3Done?.();
      stopH3Prog?.();
      stopH3Done?.();
      stopWaProg?.();
      stopWaDone?.();
      stopLxProg?.();
      stopLxDone?.();
    };
  }, [modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot, scan, onModelsChanged, zh]);

  const isMacApple = platform?.os === "macos" || /apple\s+m\d/i.test(platform?.gpu_summary ?? "");
  const isAmdGpu = /amd|radeon/i.test(platform?.gpu_summary ?? "");
  const isBlackwell5090 = /5090|5080|5070|sm_?120/i.test(platform?.gpu_summary ?? "");
  const recommendedH3Dit = isBlackwell5090 ? "h3_dit_svdquant" : "h3_dit_nvfp4";

  async function handleDownload(kind: "s3" | "h3" | "wearact" | "loxi", componentIds: string[]) {
    if (!isTauriEnv() || downloadingKind || componentIds.length === 0) return;
    setActionError(null);
    setActionNotice(null);
    setDownloadProgress(null);
    setDownloadingKind(kind);
    try {
      if (kind === "h3") {
        await startH3ModelDownload(componentIds, modelRoot, h3ModelRoot);
      } else if (kind === "wearact") {
        await startWearActModelDownload(componentIds, modelRoot, wearactModelRoot);
      } else if (kind === "loxi") {
        await startLoxiModelDownload(componentIds, modelRoot, loxiModelRoot);
      } else {
        await startModelDownload(componentIds, modelRoot);
      }
    } catch (e) {
      setDownloadingKind(null);
      setActionError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleCancelDownload() {
    if (!downloadingKind) return;
    try {
      if (downloadingKind === "h3") {
        await cancelH3ModelDownload();
      } else if (downloadingKind === "wearact") {
        await cancelWearActModelDownload();
      } else if (downloadingKind === "loxi") {
        await cancelLoxiModelDownload();
      } else {
        await cancelModelDownload();
      }
      setActionNotice(zh ? "已取消下载（已下载的分片会保留，支持断点续传）" : "Download cancelled (partial files kept for resume)");
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleDelete(kind: "s3" | "h3" | "wearact" | "loxi", componentId: string, label: string) {
    if (!isTauriEnv() || downloadingKind || deletingKey) return;
    const confirmed = window.confirm(
      zh
        ? `确定删除本地模型组件「${label}」吗？删除后可随时重新下载。`
        : `Delete local model component "${label}"? You can re-download it at any time.`,
    );
    if (!confirmed) return;
    const key = `${kind}:${componentId}`;
    setDeletingKey(key);
    setActionError(null);
    setActionNotice(null);
    try {
      const removed = await deleteModelComponent(
        kind,
        componentId,
        modelRoot,
        h3ModelRoot,
        wearactModelRoot,
        loxiModelRoot,
      );
      setActionNotice(
        zh ? `已清理 ${removed} 个模型文件` : `Removed ${removed} model file(s)`,
      );
      await scan(modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot);
      onModelsChanged?.();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setDeletingKey(null);
    }
  }

  const activeFamilies = modules.flatMap((m) => m.families.filter((f) => f.status === "active"));
  const readyComponents = activeFamilies.reduce((acc, f) => acc + f.ready_count, 0);
  const totalComponents = activeFamilies.reduce((acc, f) => acc + f.total_count, 0);

  const visibleModules =
    activeModule === "all" ? modules : modules.filter((m) => m.id === activeModule);

  const h3StatusById = new Map((h3Report?.components ?? []).map((c) => [c.id, c]));
  const s3StatusById = new Map((s3Report?.components ?? []).map((c) => [c.id, c]));
  const wearactStatusById = new Map((wearactReport?.components ?? []).map((c) => [c.id, c]));
  const loxiStatusById = new Map((loxiReport?.components ?? []).map((c) => [c.id, c]));
  const h3CoreIds = [recommendedH3Dit, "h3_text_encoder", "h3_vae_core"];
  const h3CoreMissingIds = h3CoreIds.filter((id) => !h3StatusById.get(id)?.ready);
  const h3CoreMissingBytes = h3CoreMissingIds.reduce((sum, id) => {
    const st = h3StatusById.get(id);
    return sum + (st ? Math.max(0, st.size_bytes - st.present_bytes) : 0);
  }, 0);
  const wearactMissingIds = (wearactReport?.components ?? []).filter((c) => !c.ready).map((c) => c.id);
  const wearactMissingBytes = (wearactReport?.components ?? [])
    .filter((c) => !c.ready)
    .reduce((sum, c) => sum + Math.max(0, c.size_bytes - c.present_bytes), 0);
  const loxiMissingIds = (loxiReport?.components ?? []).filter((c) => !c.ready).map((c) => c.id);
  const loxiMissingBytes = (loxiReport?.components ?? [])
    .filter((c) => !c.ready)
    .reduce((sum, c) => sum + Math.max(0, c.size_bytes - c.present_bytes), 0);
  const h3EffectiveRoot =
    h3ModelRoot.trim() ||
    h3Report?.root ||
    (modelRoot.trim() ? `${modelRoot.trim()}${isMacApple ? "/h3" : "\\h3"}` : "");
  const wearactEffectiveRoot = wearactModelRoot.trim() || wearactReport?.root || "";
  const loxiEffectiveRoot = loxiModelRoot.trim() || loxiReport?.root || "";

  const progressPercent =
    downloadProgress && downloadProgress.total_bytes > 0
      ? Math.min(100, (downloadProgress.downloaded_bytes / downloadProgress.total_bytes) * 100)
      : 0;

  function toggleFamily(id: string) {
    setExpandedFamilies((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  return (
    <div className="page-scroll-container lc-scroll">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t(locale, "modelsTitle")}</h1>
          <p className="page-subtitle">{t(locale, "modelsSubtitle")}</p>
        </div>
        {totalComponents > 0 && (
          <span
            className={`lc-badge ${readyComponents === totalComponents ? "success" : "warning"}`}
          >
            {readyComponents} / {totalComponents} {t(locale, "installed")}
          </span>
        )}
      </div>

      {/* Root directories bar */}
      <div className="lc-card" style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="lc-field">
          <label className="lc-label">{t(locale, "modelRootLabel")}</label>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              className="lc-input"
              value={modelRoot}
              onChange={(e) => onChangeModelRoot(e.target.value)}
            />
            {isTauriEnv() && (
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={async () => {
                  const dir = await pickFolderDialog();
                  if (dir) onChangeModelRoot(dir);
                }}
              >
                <FolderOpen size={14} />
              </button>
            )}
            <button
              type="button"
              className="lc-btn-secondary"
              disabled={scanning}
              onClick={() => void scan(modelRoot, h3ModelRoot, wearactModelRoot, loxiModelRoot)}
            >
              <RefreshCw size={14} />
              <span>{t(locale, "refreshModels")}</span>
            </button>
            {isTauriEnv() && (
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={() => void openPathInExplorer(modelRoot)}
              >
                <span>{t(locale, "openFolder")}</span>
              </button>
            )}
          </div>
        </div>

        <div className="lc-field">
          <label className="lc-label">
            {t(locale, "h3ModelRootLabel")}
            <span style={{ fontWeight: 400, opacity: 0.7, marginLeft: 8 }}>
              (HuggingFace: locraftapp/h3-realtime)
            </span>
          </label>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              className="lc-input"
              placeholder={h3EffectiveRoot || "models/h3-realtime"}
              value={h3ModelRoot}
              onChange={(e) => onChangeH3ModelRoot(e.target.value)}
            />
            {isTauriEnv() && (
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={async () => {
                  const dir = await pickFolderDialog();
                  if (dir) onChangeH3ModelRoot(dir);
                }}
              >
                <FolderOpen size={14} />
              </button>
            )}
            {isTauriEnv() && h3EffectiveRoot && (
              <button
                type="button"
                className="lc-btn-secondary"
                onClick={() => void openPathInExplorer(h3EffectiveRoot)}
              >
                <span>{t(locale, "openFolder")}</span>
              </button>
            )}
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
          <div className="lc-field">
            <label className="lc-label">
              {t(locale, "wearactModelRootLabel")}
              <span style={{ fontWeight: 400, opacity: 0.7, marginLeft: 6 }}>(locraftapp/wearact-480p-fp8)</span>
            </label>
            <div style={{ display: "flex", gap: 6 }}>
              <input
                className="lc-input"
                placeholder={wearactEffectiveRoot || "models/wearact-480p-fp8"}
                value={wearactModelRoot}
                onChange={(e) => onChangeWearactModelRoot?.(e.target.value)}
              />
              {isTauriEnv() && onChangeWearactModelRoot && (
                <button
                  type="button"
                  className="lc-btn-secondary"
                  onClick={async () => {
                    const dir = await pickFolderDialog();
                    if (dir) onChangeWearactModelRoot(dir);
                  }}
                >
                  <FolderOpen size={14} />
                </button>
              )}
              {isTauriEnv() && wearactEffectiveRoot && (
                <button
                  type="button"
                  className="lc-btn-secondary"
                  onClick={() => void openPathInExplorer(wearactEffectiveRoot)}
                >
                  <span>{t(locale, "openFolder")}</span>
                </button>
              )}
            </div>
          </div>

          <div className="lc-field">
            <label className="lc-label">
              {t(locale, "loxiModelRootLabel")}
              <span style={{ fontWeight: 400, opacity: 0.7, marginLeft: 6 }}>(locraftapp/loxi-edit-fp8)</span>
            </label>
            <div style={{ display: "flex", gap: 6 }}>
              <input
                className="lc-input"
                placeholder={loxiEffectiveRoot || "models/Loxi-Edit-FP8"}
                value={loxiModelRoot}
                onChange={(e) => onChangeLoxiModelRoot?.(e.target.value)}
              />
              {isTauriEnv() && onChangeLoxiModelRoot && (
                <button
                  type="button"
                  className="lc-btn-secondary"
                  onClick={async () => {
                    const dir = await pickFolderDialog();
                    if (dir) onChangeLoxiModelRoot(dir);
                  }}
                >
                  <FolderOpen size={14} />
                </button>
              )}
              {isTauriEnv() && loxiEffectiveRoot && (
                <button
                  type="button"
                  className="lc-btn-secondary"
                  onClick={() => void openPathInExplorer(loxiEffectiveRoot)}
                >
                  <span>{t(locale, "openFolder")}</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Active download progress banner */}
      {downloadingKind && (
        <div className="lc-card model-download-banner" style={{ marginTop: 12 }}>
          <div className="model-download-banner-head">
            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
              <Loader2 size={15} className="spin" />
              <span style={{ fontWeight: 600, fontSize: 13 }}>
                {downloadingKind === "h3"
                  ? zh
                    ? "正在下载 Realita H3 模型"
                    : "Downloading Realita H3 models"
                  : downloadingKind === "wearact"
                    ? zh
                      ? "正在下载 WearAct-480p 换衣模型"
                      : "Downloading WearAct-480p try-on models"
                    : downloadingKind === "loxi"
                      ? zh
                        ? "正在下载 Loxi-Edit 换人模型"
                        : "Downloading Loxi-Edit swap models"
                      : zh
                        ? "正在下载模型组件"
                        : "Downloading model components"}
              </span>
              {downloadProgress?.phase === "verify" && (
                <span className="lc-badge accent">
                  {zh ? "SHA-256 校验中" : "Verifying SHA-256"}
                </span>
              )}
            </div>
            <button
              type="button"
              className="lc-btn-danger"
              onClick={() => void handleCancelDownload()}
            >
              <X size={13} />
              <span>{t(locale, "cancelDownload")}</span>
            </button>
          </div>
          <div className="model-progress-track">
            <div className="model-progress-fill" style={{ width: `${progressPercent.toFixed(1)}%` }} />
          </div>
          <div className="model-download-meta">
            <code className="subcomponent-path" style={{ maxWidth: "60%" }}>
              {downloadProgress?.file || (zh ? "正在连接 HuggingFace..." : "Connecting to HuggingFace...")}
            </code>
            <span className="telemetry-v">
              {downloadProgress && downloadProgress.total_bytes > 0
                ? `${formatBytes(downloadProgress.downloaded_bytes)} / ${formatBytes(downloadProgress.total_bytes)} (${progressPercent.toFixed(1)}%)${
                    downloadProgress.bytes_per_second > 0
                      ? ` · ${formatSpeed(downloadProgress.bytes_per_second)}`
                      : ""
                  }`
                : downloadProgress?.message || ""}
            </span>
          </div>
        </div>
      )}

      {actionError && (
        <div className="lc-badge danger" style={{ marginTop: 10, borderRadius: 8, padding: "8px 12px" }}>
          {actionError}
        </div>
      )}
      {actionNotice && !actionError && (
        <div className="lc-badge success" style={{ marginTop: 10, borderRadius: 8, padding: "8px 12px" }}>
          {actionNotice}
        </div>
      )}

      {/* Module filter pills */}
      <div className="module-tabs" style={{ marginTop: 14 }}>
        <button
          type="button"
          className={`module-tab ${activeModule === "all" ? "active" : ""}`}
          onClick={() => setActiveModule("all")}
        >
          <span>{t(locale, "moduleAll")}</span>
        </button>
        {modules.map((mod) => {
          const modReady = mod.families
            .filter((f) => f.status === "active")
            .reduce((s, f) => s + f.ready_count, 0);
          const modTotal = mod.families
            .filter((f) => f.status === "active")
            .reduce((s, f) => s + f.total_count, 0);
          return (
            <button
              key={mod.id}
              type="button"
              className={`module-tab ${activeModule === mod.id ? "active" : ""}`}
              onClick={() => setActiveModule(mod.id)}
            >
              {moduleIcon(mod.id)}
              <span>{zh ? mod.name_zh : mod.name_en}</span>
              <span className="module-tab-count">
                {modReady}/{modTotal}
              </span>
            </button>
          );
        })}
      </div>

      {/* Module sections -> Model Families -> Sub-components */}
      <div className="module-sections">
        {visibleModules.map((mod) => (
          <section key={mod.id} className="module-section">
            <div className="module-section-header">
              <div className="module-section-title">
                {moduleIcon(mod.id)}
                <h2>{zh ? mod.name_zh : mod.name_en}</h2>
              </div>
              <span className="page-subtitle" style={{ margin: 0 }}>
                {zh ? mod.subtitle_zh : mod.subtitle_en}
              </span>
            </div>

            <div className="family-list">
              {mod.families.map((fam) => {
                const isPlanned = fam.status === "planned";
                const isH3Family = fam.id === "realita-h3";
                const isWearActFamily = fam.id === "wearact-480p";
                const isLoxiFamily = fam.id === "loxi-edit";
                const isManagedMultiComp = isH3Family || isWearActFamily || isLoxiFamily;
                const multiKind: "h3" | "wearact" | "loxi" = isH3Family
                  ? "h3"
                  : isWearActFamily
                    ? "wearact"
                    : "loxi";
                const multiReport = isH3Family
                  ? h3Report
                  : isWearActFamily
                    ? wearactReport
                    : isLoxiFamily
                      ? loxiReport
                      : null;
                const multiStatusById = isH3Family
                  ? h3StatusById
                  : isWearActFamily
                    ? wearactStatusById
                    : loxiStatusById;
                const isExpanded = expandedFamilies[fam.id] ?? !isPlanned;
                const s3ManifestId = S3_FAMILY_MANIFEST_MAP[fam.id];
                const s3ManifestComp = s3ManifestId ? s3StatusById.get(s3ManifestId) : undefined;
                const canDownloadS3 = Boolean(
                  isTauriEnv() && s3ManifestId && s3ManifestComp && !s3ManifestComp.ready && s3Report?.can_download !== false,
                );

                const badgeClass =
                  fam.ready_count === fam.total_count && fam.total_count > 0
                    ? "success"
                    : fam.ready_count > 0
                      ? "accent"
                      : isPlanned
                        ? "neutral"
                        : "warning";
                const badgeLabel =
                  fam.ready_count === fam.total_count && fam.total_count > 0
                    ? `${t(locale, "installed")} · ${fam.ready_count}/${fam.total_count}`
                    : fam.ready_count > 0
                      ? `${t(locale, "partial")} · ${fam.ready_count}/${fam.total_count}`
                      : isPlanned
                        ? t(locale, "planned")
                        : `${t(locale, "missing")} · 0/${fam.total_count}`;

                return (
                  <div
                    key={fam.id}
                    className={`lc-card family-card ${isPlanned ? "planned" : ""}`}
                  >
                    <div
                      className="family-card-header"
                      onClick={() => toggleFamily(fam.id)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") toggleFamily(fam.id);
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                        {isExpanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                        <div>
                          <div style={{ fontWeight: 600, fontSize: 14 }}>{fam.name}</div>
                          <div className="page-subtitle" style={{ marginTop: 2 }}>
                            {zh ? fam.description_zh : fam.description_en}
                          </div>
                        </div>
                      </div>
                      <div
                        style={{ display: "flex", alignItems: "center", gap: 10, flexShrink: 0 }}
                        onClick={(e) => e.stopPropagation()}
                      >
                        {isH3Family && isTauriEnv() && h3CoreMissingIds.length > 0 && h3Report?.can_download !== false && (
                          <button
                            type="button"
                            className="lc-btn-primary"
                            disabled={Boolean(downloadingKind)}
                            onClick={() => void handleDownload("h3", h3CoreMissingIds)}
                          >
                            <Download size={13} />
                            <span>
                              {t(locale, "downloadH3Core")}
                              {h3CoreMissingBytes > 0 ? ` (${formatBytes(h3CoreMissingBytes)})` : ""}
                            </span>
                          </button>
                        )}
                        {isWearActFamily && isTauriEnv() && wearactMissingIds.length > 0 && wearactReport?.can_download !== false && (
                          <button
                            type="button"
                            className="lc-btn-primary"
                            disabled={Boolean(downloadingKind)}
                            onClick={() => void handleDownload("wearact", wearactMissingIds)}
                          >
                            <Download size={13} />
                            <span>
                              {t(locale, "downloadWearActCore")}
                              {wearactMissingBytes > 0 ? ` (${formatBytes(wearactMissingBytes)})` : ""}
                            </span>
                          </button>
                        )}
                        {isLoxiFamily && isTauriEnv() && loxiMissingIds.length > 0 && loxiReport?.can_download !== false && (
                          <button
                            type="button"
                            className="lc-btn-primary"
                            disabled={Boolean(downloadingKind)}
                            onClick={() => void handleDownload("loxi", loxiMissingIds)}
                          >
                            <Download size={13} />
                            <span>
                              {t(locale, "downloadLoxiCore")}
                              {loxiMissingBytes > 0 ? ` (${formatBytes(loxiMissingBytes)})` : ""}
                            </span>
                          </button>
                        )}
                        {!isManagedMultiComp && canDownloadS3 && s3ManifestId && (
                          <button
                            type="button"
                            className="lc-btn-secondary"
                            disabled={Boolean(downloadingKind)}
                            onClick={() => void handleDownload("s3", [s3ManifestId])}
                          >
                            <Download size={13} />
                            <span>
                              {t(locale, "downloadModel")}
                              {s3ManifestComp
                                ? ` (${formatBytes(Math.max(0, s3ManifestComp.size_bytes - s3ManifestComp.present_bytes))})`
                                : ""}
                            </span>
                          </button>
                        )}
                        {!isManagedMultiComp &&
                          isTauriEnv() &&
                          s3ManifestId &&
                          s3ManifestId !== "core_video" &&
                          s3ManifestId !== "audio" &&
                          s3ManifestComp &&
                          s3ManifestComp.present_bytes > 0 && (
                            <button
                              type="button"
                              className="lc-btn-danger"
                              disabled={Boolean(downloadingKind) || Boolean(deletingKey)}
                              onClick={() => void handleDelete("s3", s3ManifestId, fam.name)}
                              title={t(locale, "deleteModel")}
                            >
                              <Trash2 size={13} />
                            </button>
                          )}
                        {fam.total_size_bytes > 0 && (
                          <span className="telemetry-v">{formatBytes(fam.total_size_bytes)}</span>
                        )}
                        <span className={`lc-badge ${badgeClass}`}>{badgeLabel}</span>
                      </div>
                    </div>

                    {isExpanded && (
                      <div className="subcomponent-list">
                        {isH3Family && (
                          <div className="h3-family-info-bar">
                            <span className="page-subtitle" style={{ margin: 0 }}>
                              {zh
                                ? `推荐 DiT：${isMacApple ? "Swift MLX Q4/Q8 (Apple Silicon)" : isBlackwell5090 ? "SVDQuant NVFP4 (RTX 5090)" : isAmdGpu ? "NVFP4 ConvRot (AMD ROCm / HIP)" : "NVFP4 ConvRot (RTX 4090 / SM89)"} · 共享 MOSS TTS / SenseVoice / Silero VAD`
                                : `Recommended DiT: ${isMacApple ? "Swift MLX Q4/Q8 (Apple Silicon)" : isBlackwell5090 ? "SVDQuant NVFP4 (RTX 5090)" : isAmdGpu ? "NVFP4 ConvRot (AMD ROCm / HIP)" : "NVFP4 ConvRot (RTX 4090 / SM89)"} · Shares MOSS TTS / SenseVoice / Silero VAD`}
                            </span>
                            {h3Report && !h3Report.engine_available && onOpenEngineSettings && (
                              <button
                                type="button"
                                className="lc-btn-secondary"
                                style={{ padding: "4px 10px", fontSize: 12 }}
                                onClick={onOpenEngineSettings}
                              >
                                {t(locale, "goEngineSettings")}
                              </button>
                            )}
                          </div>
                        )}

                        {fam.components.map((comp) => {
                          const multiComp = isManagedMultiComp ? multiStatusById.get(comp.id) : undefined;
                          const isReady = isManagedMultiComp ? Boolean(multiComp?.ready) || comp.exists : comp.exists;
                          const isPartial =
                            isManagedMultiComp && multiComp
                              ? !multiComp.ready && multiComp.present_bytes > 0
                              : false;
                          const hasFilesOnDisk = isManagedMultiComp
                            ? Boolean(multiComp && multiComp.present_bytes > 0) || comp.exists
                            : comp.exists;
                          const isRecommended = isH3Family && comp.id === recommendedH3Dit;
                          const isActiveDownload =
                            isManagedMultiComp &&
                            downloadingKind === multiKind &&
                            downloadProgress?.component_id === comp.id;

                          return (
                            <div key={comp.id} className="subcomponent-row">
                              <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flexWrap: "wrap" }}>
                                <span
                                  className={`status-dot ${
                                    isReady ? "success" : isPartial ? "accent" : isPlanned ? "" : "warning"
                                  }`}
                                />
                                <span style={{ fontWeight: 500, fontSize: 13 }}>{comp.name}</span>
                                <span className="lc-badge neutral">{comp.category}</span>
                                {isRecommended && (
                                  <span className="lc-badge accent">
                                    {zh ? "当前显卡推荐" : "Recommended"}
                                  </span>
                                )}
                                {isManagedMultiComp && multiComp && (
                                  <span className="page-subtitle" style={{ margin: 0, fontSize: 11.5 }}>
                                    {multiComp.files_done}/{multiComp.files_total}
                                  </span>
                                )}
                              </div>
                              <div
                                style={{
                                  display: "flex",
                                  alignItems: "center",
                                  gap: 10,
                                  flexShrink: 0,
                                }}
                              >
                                <code className="subcomponent-path">{comp.rel_path}</code>
                                <span className="telemetry-v" style={{ minWidth: 92, textAlign: "right" }}>
                                  {isManagedMultiComp && multiComp
                                    ? isReady
                                      ? formatBytes(comp.size_bytes > 0 ? comp.size_bytes : multiComp.size_bytes)
                                      : multiComp.present_bytes > 0
                                        ? `${formatBytes(multiComp.present_bytes)} / ${formatBytes(multiComp.size_bytes)}`
                                        : formatBytes(multiComp.size_bytes)
                                    : comp.exists
                                      ? formatBytes(comp.size_bytes)
                                      : "—"}
                                </span>
                                {isManagedMultiComp && isTauriEnv() && multiComp && (
                                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                                    {!isReady && multiReport?.can_download !== false && (
                                      <button
                                        type="button"
                                        className="lc-btn-secondary"
                                        style={{ padding: "4px 9px", fontSize: 12 }}
                                        disabled={Boolean(downloadingKind)}
                                        onClick={() => void handleDownload(multiKind, [comp.id])}
                                      >
                                        {isActiveDownload ? (
                                          <Loader2 size={12} className="spin" />
                                        ) : (
                                          <Download size={12} />
                                        )}
                                        <span>
                                          {isPartial
                                            ? t(locale, "resumeDownload")
                                            : t(locale, "downloadModel")}
                                        </span>
                                      </button>
                                    )}
                                    {hasFilesOnDisk && (
                                      <button
                                        type="button"
                                        className="lc-btn-danger"
                                        style={{ padding: "4px 8px" }}
                                        disabled={Boolean(downloadingKind) || deletingKey === `${multiKind}:${comp.id}`}
                                        title={t(locale, "deleteModel")}
                                        onClick={() => void handleDelete(multiKind, comp.id, comp.name)}
                                      >
                                        <Trash2 size={12} />
                                      </button>
                                    )}
                                  </div>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
