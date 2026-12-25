import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  ChevronRight,
  Columns2,
  Cpu,
  ExternalLink,
  Film,
  FlipHorizontal2,
  Gauge,
  Image as ImageIcon,
  Loader2,
  Play,
  Radio,
  RefreshCw,
  Shirt,
  SlidersHorizontal,
  Sparkles,
  Square,
  Upload,
  Users,
  Video,
  X,
} from "lucide-react";
import type { SettingsTab } from "../components/SettingsModal";
import {
  buildWsUrl,
  fetchSwapStatus,
  fetchTryOnStatus,
  runSwapJob,
  runTryOnJob,
  SwapPreset,
  SwapStatus,
  TryOnPreset,
  TryOnStatus,
  VideoEditMetrics,
  VideoEditModelOption,
} from "../lib/api";
import { Locale } from "../lib/i18n";
import {
  DEFAULT_VIDEO_EDIT_MODELS,
  resolveMediaAssetUrl,
  resolveOutputDimensions,
  resolutionsForMode,
  VideoEditMode,
  VsrOption,
} from "../lib/videoEditConfig";

interface LiveVideoEditWorkspaceProps {
  mode: VideoEditMode;
  endpoint: string;
  locale: Locale;
  onOpenSettings?: (tab?: SettingsTab) => void;
}

type InputSourceKind = "video" | "camera";

const COPY = {
  zh: {
    tryon: {
      title: "实时换衣",
      modelCard: "模型与输入源",
      modelLabel: "换衣模型",
      targetCard: "目标服装与输出设置",
      targetLabel: "目标服装图片",
      uploadTarget: "上传衣服图片",
      reselectTarget: "更换衣服图片",
      targetHint: "支持 PNG / JPG / WebP，建议使用主体清晰的服装平铺图或上身图。",
      targetBadge: "服装图",
      promptLabel: "换衣提示词（可选，支持中英文）",
      promptPlaceholder: "例如：将人物上衣替换为目标服装，保持动作、光影与背景一致。",
      runAction: "开始实时换衣",
      runningAction: "正在实时换衣…",
      resultTitle: "实时换衣结果",
      readyBadge: "实时换衣就绪",
      liveBadge: (fps?: number) => (fps ? `实时换衣 · ${fps.toFixed(1)} fps` : "实时换衣结果"),
      waitingStage: "在左侧选择或录制目标视频并上传衣服图片，点击「开始实时换衣」查看实时结果。",
      notConfigured: "当前本地桌面端尚未配置 WearAct-480p 原生引擎；可在「设置 → 引擎与服务」连接已部署 WearAct 的 GPU 服务端点。",
      defaultFps: "35.9 fps",
      defaultVram: "10.7 GiB",
      defaultChunk: "223 ms",
      defaultTotal: "3.71 s",
      chunkLabel: "8 帧窗口",
    },
    swap: {
      title: "实时换人",
      modelCard: "模型与输入源",
      modelLabel: "换人模型",
      targetCard: "目标人物与输出设置",
      targetLabel: "目标人物图片",
      uploadTarget: "上传人物图片",
      reselectTarget: "更换人物图片",
      targetHint: "零提示词：上传清晰人物正面/半身图，自动迁移身份、面部与服饰并保留原动作与背景。",
      targetBadge: "人物图",
      promptLabel: "",
      promptPlaceholder: "",
      runAction: "开始实时换人",
      runningAction: "正在实时换人…",
      resultTitle: "实时换人结果",
      readyBadge: "实时换人就绪",
      liveBadge: (fps?: number) => (fps ? `实时换人 · ${fps.toFixed(1)} fps` : "实时换人结果"),
      waitingStage: "在左侧选择或录制目标视频并上传目标人物图片，点击「开始实时换人」查看实时结果。",
      notConfigured: "当前本地桌面端尚未配置 Loxi-Edit 原生引擎；可在「设置 → 引擎与服务」连接已部署 Loxi-Edit 的 GPU 服务端点。",
      defaultFps: "23.4 fps",
      defaultVram: "11.4 GiB",
      defaultChunk: "171 ms",
      defaultTotal: "5.48 s",
      chunkLabel: "4 帧窗口",
    },
    common: {
      inputLabel: "输入源",
      tabVideo: "目标视频",
      tabCamera: "打开摄像头",
      uploadVideo: "上传目标视频",
      reselectVideo: "更换视频",
      clear: "清除",
      videoHint: "支持 MP4 / MOV / WebM 视频文件，或直接切换到摄像头实时预览。",
      openCamera: "打开摄像头",
      closeCamera: "关闭摄像头",
      openingCamera: "正在打开摄像头…",
      mirror: "镜像",
      recordClip: "录制输入片段",
      stopRecord: "停止录制",
      recording: "录制中",
      recordedClipReady: "已录制摄像头片段，可直接用于推理",
      startLiveStream: "开启实时换衣流",
      stopLiveStream: "停止实时流",
      startingLiveStream: "正在加载常驻引擎…",
      liveStreamBadge: (fps?: number) => (fps ? `实时流 LIVE · ${fps.toFixed(1)} fps` : "实时流 LIVE"),
      popoutObs: "纯净流窗口 (OBS)",
      liveStreamHint: "常驻流式模式：5+8 帧低延迟实时渲染（约 0.7–1.5s 延迟），支持直播中实时切换服装与 OBS 虚拟摄像头采集。",
      cameraDevice: "摄像头设备",
      inputPreviewLabel: "输入预览窗口",
      previewVideoBadge: "目标视频预览",
      previewCameraBadge: "摄像头实时预览",
      previewEmptyVideo: "请上传目标视频（或选择官方示例）以在此预览",
      previewEmptyCamera: "点击「打开摄像头」开启实时画面预览",
      presetsLabel: "示例素材",
      outputSizeLabel: "输出尺寸",
      vsrLabel: "画质超分 (VSR)",
      vsrOff: "关闭（原生输出）",
      vsr2x: "NanoVSR 2× 超分",
      vsr4x: "NanoVSR 4× 超分",
      actualOutput: "实际输出",
      vsrNotInstalled: "未检测到本地 NanoVSR 权重（可前往模型管理下载）",
      goModels: "模型管理",
      goEngineSettings: "引擎设置",
      engineReady: "引擎已就绪",
      engineStandby: "待连接引擎",
      cancel: "取消",
      syncReplay: "同步重播",
      compareToggle: "对比原画面",
      sourceTag: "输入画面",
      telemetryTitle: "引擎与性能遥测",
      engineName: "推理引擎",
      steadyFps: "稳态帧率",
      e2eFps: "端到端帧率",
      vram: "显存占用",
      totalTime: "总耗时",
      outputSpec: "输出规格",
      needInputAndTarget: "请先提供目标视频（或录制摄像头片段）与目标图片。",
      cameraDenied: "未获得摄像头权限，请在系统隐私设置中允许访问摄像头，或切换为「目标视频」。",
      cameraNotFound: "未检测到可用摄像头设备，请切换为「目标视频」上传文件。",
      cameraBusy: "摄像头正被其他程序占用，请关闭占用程序后重试。",
      cameraError: "无法打开摄像头：",
      refreshStatus: "刷新状态",
    },
  },
  en: {
    tryon: {
      title: "Live Try-On",
      modelCard: "Model & Input Source",
      modelLabel: "Try-On Model",
      targetCard: "Target Garment & Output",
      targetLabel: "Target Garment Image",
      uploadTarget: "Upload Garment",
      reselectTarget: "Change Garment",
      targetHint: "Supports PNG / JPG / WebP. Clear flat-lay or worn garment images work best.",
      targetBadge: "Garment",
      promptLabel: "Try-On Prompt (optional, EN / ZH)",
      promptPlaceholder: "e.g. Replace the outfit with the target garment while preserving motion and lighting.",
      runAction: "Start Live Try-On",
      runningAction: "Running Live Try-On…",
      resultTitle: "Live Try-On Result",
      readyBadge: "Live Try-On Ready",
      liveBadge: (fps?: number) => (fps ? `Live Try-On · ${fps.toFixed(1)} fps` : "Live Try-On Output"),
      waitingStage: "Select or capture a target video and upload a garment image on the left, then click Start Live Try-On.",
      notConfigured: "WearAct-480p native engine is not configured locally. Point Settings → Engine to a GPU server running WearAct.",
      defaultFps: "35.9 fps",
      defaultVram: "10.7 GiB",
      defaultChunk: "223 ms",
      defaultTotal: "3.71 s",
      chunkLabel: "8f Chunk",
    },
    swap: {
      title: "Live Swap",
      modelCard: "Model & Input Source",
      modelLabel: "Character Swap Model",
      targetCard: "Target Character & Output",
      targetLabel: "Target Character Image",
      uploadTarget: "Upload Character",
      reselectTarget: "Change Character",
      targetHint: "Zero-prompt: upload a clear target portrait to transfer identity & outfit while keeping driving motion and background.",
      targetBadge: "Character",
      promptLabel: "",
      promptPlaceholder: "",
      runAction: "Start Live Swap",
      runningAction: "Running Live Swap…",
      resultTitle: "Live Swap Result",
      readyBadge: "Live Swap Ready",
      liveBadge: (fps?: number) => (fps ? `Live Swap · ${fps.toFixed(1)} fps` : "Live Swap Output"),
      waitingStage: "Select or capture a driving video and upload a target character image on the left, then click Start Live Swap.",
      notConfigured: "Loxi-Edit native engine is not configured locally. Point Settings → Engine to a GPU server running Loxi-Edit.",
      defaultFps: "23.4 fps",
      defaultVram: "11.4 GiB",
      defaultChunk: "171 ms",
      defaultTotal: "5.48 s",
      chunkLabel: "4f Chunk",
    },
    common: {
      inputLabel: "Input Source",
      tabVideo: "Video File",
      tabCamera: "Live Camera",
      uploadVideo: "Upload Video",
      reselectVideo: "Change Video",
      clear: "Clear",
      videoHint: "Supports MP4 / MOV / WebM videos, or switch to Live Camera for direct preview.",
      openCamera: "Open Camera",
      closeCamera: "Stop Camera",
      openingCamera: "Opening camera…",
      mirror: "Mirror",
      recordClip: "Record Clip",
      stopRecord: "Stop Recording",
      recording: "Recording",
      recordedClipReady: "Camera clip recorded and ready for inference",
      startLiveStream: "Start Live Stream",
      stopLiveStream: "Stop Live Stream",
      startingLiveStream: "Loading live worker…",
      liveStreamBadge: (fps?: number) => (fps ? `LIVE · ${fps.toFixed(1)} fps` : "LIVE"),
      popoutObs: "Clean Feed (OBS)",
      liveStreamHint: "Persistent 5+8f streaming (~0.7–1.5s latency) with in-flight garment hot-swap & clean feed window for OBS / Virtual Camera.",
      cameraDevice: "Camera Device",
      inputPreviewLabel: "Input Preview",
      previewVideoBadge: "Video Preview",
      previewCameraBadge: "Live Camera",
      previewEmptyVideo: "Upload a target video (or pick a preset) to preview here",
      previewEmptyCamera: "Click Open Camera to preview your webcam feed",
      presetsLabel: "Presets",
      outputSizeLabel: "Output Size",
      vsrLabel: "Super-Resolution (VSR)",
      vsrOff: "Off (Native)",
      vsr2x: "NanoVSR 2×",
      vsr4x: "NanoVSR 4×",
      actualOutput: "Actual Output",
      vsrNotInstalled: "Local NanoVSR weight not detected (install in Models)",
      goModels: "Models",
      goEngineSettings: "Engine Settings",
      engineReady: "Engine Ready",
      engineStandby: "Engine Standby",
      cancel: "Cancel",
      syncReplay: "Sync Replay",
      compareToggle: "Compare Input",
      sourceTag: "Input",
      telemetryTitle: "Engine & Latency Telemetry",
      engineName: "Engine",
      steadyFps: "Steady FPS",
      e2eFps: "E2E FPS",
      vram: "Peak VRAM",
      totalTime: "Total Time",
      outputSpec: "Output Spec",
      needInputAndTarget: "Please provide a target video (or recorded camera clip) and a target image first.",
      cameraDenied: "Camera permission denied. Allow camera access in system privacy settings or switch to Video File.",
      cameraNotFound: "No camera device detected. Switch to Video File to upload a video.",
      cameraBusy: "Camera is in use by another app. Close it and try again.",
      cameraError: "Could not open camera: ",
      refreshStatus: "Refresh",
    },
  },
} as const;

export function LiveVideoEditWorkspace({
  mode,
  endpoint,
  locale,
  onOpenSettings,
}: LiveVideoEditWorkspaceProps) {
  const zh = locale === "zh";
  const mc = COPY[locale][mode];
  const cc = COPY[locale].common;
  const resolutions = useMemo(() => resolutionsForMode(mode), [mode]);
  const defaultModels = DEFAULT_VIDEO_EDIT_MODELS[mode];

  const [tryonStatus, setTryonStatus] = useState<TryOnStatus | null>(null);
  const [swapStatus, setSwapStatus] = useState<SwapStatus | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);

  const [selectedModelId, setSelectedModelId] = useState<string>(defaultModels[0].id);
  const [inputSource, setInputSource] = useState<InputSourceKind>("video");
  const [resolutionKey, setResolutionKey] = useState<string>(resolutions[0].key);
  const [vsr, setVsr] = useState<VsrOption>("off");

  // Video file & presets state
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [targetPresetId, setTargetPresetId] = useState<string>("");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoObjectUrl, setVideoObjectUrl] = useState<string>("");
  const [activeInputUrl, setActiveInputUrl] = useState<string>("");

  // Target garment / person image state
  const [targetImageFile, setTargetImageFile] = useState<File | null>(null);
  const [targetImageObjectUrl, setTargetImageObjectUrl] = useState<string>("");
  const [activeTargetImageUrl, setActiveTargetImageUrl] = useState<string>("");
  const [prompt, setPrompt] = useState<string>("");

  // Camera state
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraOpening, setCameraOpening] = useState(false);
  const [cameraMirror, setCameraMirror] = useState(true);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraDevices, setCameraDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [recordedClip, setRecordedClip] = useState<File | null>(null);

  // Result stage & telemetry state
  const [running, setRunning] = useState(false);
  const [liveStreaming, setLiveStreaming] = useState(false);
  const [liveConnecting, setLiveConnecting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [compareMode, setCompareMode] = useState(false);
  const [activeOutputUrl, setActiveOutputUrl] = useState<string>("");
  const [metrics, setMetrics] = useState<VideoEditMetrics | null>(null);
  const [telemetryOpen, setTelemetryOpen] = useState(true);

  const videoPickerRef = useRef<HTMLInputElement>(null);
  const targetPickerRef = useRef<HTMLInputElement>(null);
  const previewVideoRef = useRef<HTMLVideoElement>(null);
  const compareSrcVideoRef = useRef<HTMLVideoElement>(null);
  const outputVideoRef = useRef<HTMLVideoElement>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordTimerRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const liveWsRef = useRef<WebSocket | null>(null);
  const liveCaptureTimerRef = useRef<number | null>(null);
  const livePlayTimerRef = useRef<number | null>(null);
  const livePopoutRef = useRef<Window | null>(null);
  const liveInFlightRef = useRef<boolean>(false);
  const liveChunkIdxRef = useRef<number>(0);
  const liveFrameBufRef = useRef<Uint8Array[]>([]);
  const livePlayQueueRef = useRef<ImageData[]>([]);
  const liveDimsRef = useRef<{ w: number; h: number }>({ w: 480, h: 832 });
  const liveMirrorRef = useRef<boolean>(cameraMirror);
  liveMirrorRef.current = cameraMirror;

  const stopLiveStream = useCallback(() => {
    if (liveCaptureTimerRef.current !== null) {
      window.clearInterval(liveCaptureTimerRef.current);
      liveCaptureTimerRef.current = null;
    }
    if (livePlayTimerRef.current !== null) {
      window.clearInterval(livePlayTimerRef.current);
      livePlayTimerRef.current = null;
    }
    if (liveWsRef.current) {
      try {
        if (liveWsRef.current.readyState === WebSocket.OPEN) {
          liveWsRef.current.send(JSON.stringify({ type: "stop" }));
        }
        liveWsRef.current.close();
      } catch {
        // ignore
      }
      liveWsRef.current = null;
    }
    liveInFlightRef.current = false;
    liveChunkIdxRef.current = 0;
    liveFrameBufRef.current = [];
    livePlayQueueRef.current = [];
    if (livePopoutRef.current && !livePopoutRef.current.closed) {
      livePopoutRef.current.close();
    }
    livePopoutRef.current = null;
    setLiveConnecting(false);
    setLiveStreaming(false);
  }, []);

  const stopCamera = useCallback(() => {
    stopLiveStream();
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      try {
        recorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    recorderRef.current = null;
    if (recordTimerRef.current !== null) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    setRecording(false);
    setRecordSeconds(0);
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (previewVideoRef.current) {
      previewVideoRef.current.srcObject = null;
    }
    if (compareSrcVideoRef.current) {
      compareSrcVideoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  // Cleanup camera, abort controller, and object URLs on unmount or mode switch.
  useEffect(() => {
    return () => {
      stopCamera();
      abortRef.current?.abort();
    };
  }, [stopCamera]);

  useEffect(() => {
    return () => {
      if (videoObjectUrl) URL.revokeObjectURL(videoObjectUrl);
    };
  }, [videoObjectUrl]);

  useEffect(() => {
    return () => {
      if (targetImageObjectUrl) URL.revokeObjectURL(targetImageObjectUrl);
    };
  }, [targetImageObjectUrl]);

  const loadStatus = useCallback(async () => {
    setStatusLoading(true);
    try {
      if (mode === "tryon") {
        const data = await fetchTryOnStatus(endpoint);
        setTryonStatus(data);
        if (data.default_resolution) {
          setResolutionKey((cur) => cur || data.default_resolution || resolutions[0].key);
        }
        if (data.presets?.length > 0) {
          setSelectedPresetId((cur) => {
            if (cur) return cur;
            const first = data.presets[0];
            setTargetPresetId(first.id);
            setPrompt((p) => p || first.prompt_en || "");
            setActiveInputUrl((u) => u || resolveMediaAssetUrl(endpoint, first.input_url));
            setActiveTargetImageUrl((u) => u || resolveMediaAssetUrl(endpoint, first.garment_url));
            if (first.cached_output_url) {
              setActiveOutputUrl((u) => u || resolveMediaAssetUrl(endpoint, first.cached_output_url!));
              setMetrics((m) => m || first.cached_metrics);
            }
            return first.id;
          });
        }
      } else {
        const data = await fetchSwapStatus(endpoint);
        setSwapStatus(data);
        const defRes = data.default_resolution || resolutions[0].key;
        setResolutionKey((cur) => cur || defRes);
        if (data.presets?.length > 0) {
          setSelectedPresetId((cur) => {
            if (cur) return cur;
            const first = data.presets[0];
            setTargetPresetId(first.id);
            setActiveInputUrl((u) => u || resolveMediaAssetUrl(endpoint, first.input_url));
            setActiveTargetImageUrl((u) => u || resolveMediaAssetUrl(endpoint, first.ref_url));
            const out = first.cached_outputs?.[defRes];
            if (out) {
              setActiveOutputUrl((u) => u || resolveMediaAssetUrl(endpoint, out));
              setMetrics((m) => m || first.cached_metrics?.[defRes] || null);
            }
            return first.id;
          });
        }
      }
    } catch {
      // Backend might still be starting or offline; keep UI interactive with defaults.
    } finally {
      setStatusLoading(false);
    }
  }, [endpoint, mode, resolutions]);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  // Attach active MediaStream to preview & compare video elements whenever view changes.
  useEffect(() => {
    const stream = streamRef.current;
    if (!cameraActive || !stream) return;
    if (previewVideoRef.current && previewVideoRef.current.srcObject !== stream) {
      previewVideoRef.current.srcObject = stream;
      void previewVideoRef.current.play().catch(() => {});
    }
    if (compareMode && compareSrcVideoRef.current && compareSrcVideoRef.current.srcObject !== stream) {
      compareSrcVideoRef.current.srcObject = stream;
      void compareSrcVideoRef.current.play().catch(() => {});
    }
  }, [cameraActive, compareMode, inputSource]);

  const statusObj = mode === "tryon" ? tryonStatus : swapStatus;
  const backendAvailable = Boolean(statusObj?.available);
  const vsrAvailable = statusObj?.vsr_available;

  const modelOptions: VideoEditModelOption[] = useMemo(() => {
    if (statusObj?.models && statusObj.models.length > 0) {
      return statusObj.models;
    }
    return defaultModels.map((m) => ({
      id: m.id,
      name: m.name,
      available: backendAvailable,
    }));
  }, [statusObj?.models, defaultModels, backendAvailable]);

  const dims = useMemo(
    () => resolveOutputDimensions(mode, resolutionKey, vsr),
    [mode, resolutionKey, vsr],
  );

  async function openCamera(deviceIdOverride?: string) {
    if (cameraOpening) return;
    setCameraOpening(true);
    setCameraError(null);
    stopCamera();
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(cc.cameraNotFound);
      }
      const targetDevice = deviceIdOverride ?? selectedDeviceId;
      const videoConstraint: MediaTrackConstraints = targetDevice
        ? { deviceId: { exact: targetDevice }, width: { ideal: 720 }, height: { ideal: 1280 } }
        : { facingMode: "user", width: { ideal: 720 }, height: { ideal: 1280 } };
      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraint,
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      setInputSource("camera");
      const allDevices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
      const cams = allDevices.filter((d) => d.kind === "videoinput");
      setCameraDevices(cams);
      const activeTrack = stream.getVideoTracks()[0];
      const activeId = activeTrack?.getSettings()?.deviceId;
      if (activeId) setSelectedDeviceId(activeId);
    } catch (err) {
      const domName = err instanceof DOMException ? err.name : "";
      if (domName === "NotAllowedError" || domName === "SecurityError") {
        setCameraError(cc.cameraDenied);
      } else if (domName === "NotFoundError" || domName === "DevicesNotFoundError") {
        setCameraError(cc.cameraNotFound);
      } else if (domName === "NotReadableError") {
        setCameraError(cc.cameraBusy);
      } else {
        setCameraError(`${cc.cameraError}${err instanceof Error ? err.message : String(err)}`);
      }
      setCameraActive(false);
    } finally {
      setCameraOpening(false);
    }
  }

  function startRecordingCameraClip() {
    const stream = streamRef.current;
    if (!stream || recording) return;
    setCameraError(null);
    try {
      const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
        ? "video/webm;codecs=vp9"
        : MediaRecorder.isTypeSupported("video/webm")
          ? "video/webm"
          : "";
      const rec = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      const chunks: BlobPart[] = [];
      rec.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      rec.onstop = () => {
        if (recordTimerRef.current !== null) {
          window.clearInterval(recordTimerRef.current);
          recordTimerRef.current = null;
        }
        setRecording(false);
        if (chunks.length > 0) {
          const blob = new Blob(chunks, { type: mimeType || "video/webm" });
          const file = new File([blob], `camera-clip-${Date.now()}.webm`, {
            type: blob.type || "video/webm",
          });
          setRecordedClip(file);
        }
      };
      recorderRef.current = rec;
      setRecordSeconds(0);
      setRecording(true);
      rec.start(250);
      recordTimerRef.current = window.setInterval(() => {
        setRecordSeconds((s) => {
          const next = s + 1;
          if (next >= 10) {
            rec.stop();
          }
          return next;
        });
      }, 1000);
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : String(err));
      setRecording(false);
    }
  }

  function stopRecordingCameraClip() {
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
  }

  function handleSelectVideoFile(file: File | null) {
    setSelectedPresetId("");
    setVideoFile(file);
    if (videoObjectUrl) URL.revokeObjectURL(videoObjectUrl);
    if (file) {
      const url = URL.createObjectURL(file);
      setVideoObjectUrl(url);
      setActiveInputUrl(url);
    } else {
      setVideoObjectUrl("");
      setActiveInputUrl("");
    }
  }

  function handleSelectTargetImage(file: File | null) {
    setTargetPresetId("");
    setTargetImageFile(file);
    if (targetImageObjectUrl) URL.revokeObjectURL(targetImageObjectUrl);
    if (file) {
      const url = URL.createObjectURL(file);
      setTargetImageObjectUrl(url);
      setActiveTargetImageUrl(url);
      // Hot-swap garment while live streaming without restarting wearact_native.
      if (liveWsRef.current && liveWsRef.current.readyState === WebSocket.OPEN) {
        void file.arrayBuffer().then((ab) => {
          const pkt = new Uint8Array(1 + ab.byteLength);
          pkt[0] = 0x03;
          pkt.set(new Uint8Array(ab), 1);
          liveWsRef.current?.send(pkt);
          liveChunkIdxRef.current = 0;
          liveFrameBufRef.current = [];
        });
      }
    } else {
      setTargetImageObjectUrl("");
      setActiveTargetImageUrl("");
    }
  }

  async function startLiveTryOnStream() {
    if (mode !== "tryon" || !cameraActive || liveStreaming || liveConnecting) return;
    if (!targetImageFile && !targetPresetId) {
      setErrorMsg(cc.needInputAndTarget);
      return;
    }
    setErrorMsg(null);
    setLiveConnecting(true);

    const wsUrl = buildWsUrl(endpoint, "/api/tryon/live-ws");
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    liveWsRef.current = ws;
    liveInFlightRef.current = false;
    liveChunkIdxRef.current = 0;
    liveFrameBufRef.current = [];
    livePlayQueueRef.current = [];

    const offscreen = document.createElement("canvas");
    const offCtx = offscreen.getContext("2d", { willReadFrequently: true });

    ws.onopen = async () => {
      try {
        if (targetImageFile) {
          const ab = await targetImageFile.arrayBuffer();
          const pkt = new Uint8Array(1 + ab.byteLength);
          pkt[0] = 0x03;
          pkt.set(new Uint8Array(ab), 1);
          ws.send(pkt);
        }
        ws.send(
          JSON.stringify({
            type: "start",
            resolution: resolutionKey,
            garment_preset_id: targetImageFile ? "" : targetPresetId,
          }),
        );
      } catch (e) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
        stopLiveStream();
      }
    };

    ws.onerror = () => {
      setErrorMsg(zh ? "实时换衣流 WebSocket 连接失败" : "Live try-on WebSocket connection failed");
      stopLiveStream();
    };

    ws.onclose = () => {
      if (liveWsRef.current === ws) {
        stopLiveStream();
      }
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "ready") {
            const w = Number(msg.width) || 480;
            const h = Number(msg.height) || 832;
            liveDimsRef.current = { w, h };
            offscreen.width = w;
            offscreen.height = h;
            if (liveCanvasRef.current) {
              liveCanvasRef.current.width = w;
              liveCanvasRef.current.height = h;
            }
            setLiveConnecting(false);
            setLiveStreaming(true);
            setMetrics((prev) => ({
              ...(prev ?? {}),
              gpu: msg.gpu || prev?.gpu,
              vram_used_gib: typeof msg.vram_used_gib === "number" ? msg.vram_used_gib : prev?.vram_used_gib,
              width: w,
              height: h,
            }));

            // Capture webcam frames at ~20 fps, center-cropped to WxH, and submit 5+8 chunks
            liveCaptureTimerRef.current = window.setInterval(() => {
              const vid = previewVideoRef.current;
              if (!vid || !offCtx || vid.readyState < 2 || ws.readyState !== WebSocket.OPEN) return;
              const vw = vid.videoWidth;
              const vh = vid.videoHeight;
              if (!vw || !vh) return;
              const targetAspect = w / h;
              const srcAspect = vw / vh;
              let sx = 0, sy = 0, sw = vw, sh = vh;
              if (srcAspect > targetAspect) {
                sw = vh * targetAspect;
                sx = (vw - sw) / 2;
              } else {
                sh = vw / targetAspect;
                sy = (vh - sh) / 2;
              }
              offCtx.save();
              if (liveMirrorRef.current) {
                offCtx.translate(w, 0);
                offCtx.scale(-1, 1);
              }
              offCtx.drawImage(vid, sx, sy, sw, sh, 0, 0, w, h);
              offCtx.restore();

              const rgba = offCtx.getImageData(0, 0, w, h).data;
              const rgb = new Uint8Array(w * h * 3);
              for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
                rgb[j] = rgba[i];
                rgb[j + 1] = rgba[i + 1];
                rgb[j + 2] = rgba[i + 2];
              }
              const needFrames = liveChunkIdxRef.current === 0 ? 5 : 8;
              liveFrameBufRef.current.push(rgb);
              // Drop oldest frames if GPU is busy so live latency never accumulates.
              if (liveFrameBufRef.current.length > needFrames) {
                liveFrameBufRef.current.splice(0, liveFrameBufRef.current.length - needFrames);
              }
              if (!liveInFlightRef.current && liveFrameBufRef.current.length >= needFrames) {
                const batch = liveFrameBufRef.current.splice(0, needFrames);
                const frameBytes = w * h * 3;
                const pkt = new Uint8Array(13 + needFrames * frameBytes);
                const dv = new DataView(pkt.buffer);
                pkt[0] = 0x02;
                dv.setUint32(1, needFrames, true);
                dv.setUint32(5, w, true);
                dv.setUint32(9, h, true);
                for (let k = 0; k < needFrames; k++) {
                  pkt.set(batch[k], 13 + k * frameBytes);
                }
                liveInFlightRef.current = true;
                ws.send(pkt);
              }
            }, 48);

            // Smooth ~21 fps canvas playback loop for decoded RGB chunks
            livePlayTimerRef.current = window.setInterval(() => {
              const canvas = liveCanvasRef.current;
              if (!canvas || livePlayQueueRef.current.length === 0) return;
              const ctx = canvas.getContext("2d");
              if (!ctx) return;
              const next = livePlayQueueRef.current.shift();
              if (next) {
                if (canvas.width !== next.width || canvas.height !== next.height) {
                  canvas.width = next.width;
                  canvas.height = next.height;
                }
                ctx.putImageData(next, 0, 0);
              }
            }, 46);
          } else if (msg.type === "error") {
            setErrorMsg(msg.message || "Live try-on worker error");
            stopLiveStream();
          }
        } catch {
          // ignore
        }
        return;
      }

      const buf = new Uint8Array(ev.data as ArrayBuffer);
      if (buf.length >= 21 && buf[0] === 0x02) {
        const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
        const w = dv.getUint32(1, true);
        const h = dv.getUint32(5, true);
        const numFrames = dv.getUint32(9, true);
        const wallMs = dv.getUint32(13, true) / 10.0;
        const vramGib = dv.getUint32(17, true) / 1024.0;
        const frameBytes = w * h * 3;
        liveInFlightRef.current = false;
        liveChunkIdxRef.current += 1;

        for (let f = 0; f < numFrames; f++) {
          const off = 21 + f * frameBytes;
          if (off + frameBytes > buf.length) break;
          const rgba = new Uint8ClampedArray(w * h * 4);
          for (let i = 0, j = 0; i < frameBytes; i += 3, j += 4) {
            rgba[j] = buf[off + i];
            rgba[j + 1] = buf[off + i + 1];
            rgba[j + 2] = buf[off + i + 2];
            rgba[j + 3] = 255;
          }
          livePlayQueueRef.current.push(new ImageData(rgba, w, h));
        }
        // Keep queue tightly bounded to ~16 frames (< 0.8s buffer)
        if (livePlayQueueRef.current.length > 16) {
          livePlayQueueRef.current.splice(0, livePlayQueueRef.current.length - 16);
        }
        const chunkFps = numFrames * 1000.0 / Math.max(wallMs, 1.0);
        setMetrics((prev) => ({
          ...(prev ?? {}),
          steady_fps: chunkFps,
          e2e_fps: chunkFps,
          mean_steady_ms: wallMs,
          vram_used_gib: vramGib,
          width: w,
          height: h,
        }));
      }
    };
  }

  function openObsCleanFeed() {
    const canvas = liveCanvasRef.current;
    if (!canvas) return;
    const capture = (canvas as HTMLCanvasElement & { captureStream?: (fps?: number) => MediaStream }).captureStream;
    if (!capture) return;
    const pop = window.open("", "locavatar_tryon_obs_feed", "width=480,height=832,menubar=no,toolbar=no,location=no,status=no");
    if (!pop) return;
    livePopoutRef.current = pop;
    pop.document.title = "LocAvatar Live Try-On Clean Feed (OBS)";
    pop.document.body.style.margin = "0";
    pop.document.body.style.background = "#000";
    pop.document.body.style.overflow = "hidden";
    const vid = pop.document.createElement("video");
    vid.autoplay = true;
    vid.playsInline = true;
    vid.muted = true;
    vid.style.width = "100vw";
    vid.style.height = "100vh";
    vid.style.objectFit = "contain";
    vid.srcObject = capture.call(canvas, 24);
    pop.document.body.innerHTML = "";
    pop.document.body.appendChild(vid);
    void vid.play().catch(() => {});
  }

  function selectTryOnPreset(preset: TryOnPreset) {
    stopCamera();
    setInputSource("video");
    setSelectedPresetId(preset.id);
    setTargetPresetId(preset.id);
    setVideoFile(null);
    setTargetImageFile(null);
    setPrompt(zh ? preset.prompt_zh || preset.prompt_en : preset.prompt_en);
    setActiveInputUrl(resolveMediaAssetUrl(endpoint, preset.input_url));
    setActiveTargetImageUrl(resolveMediaAssetUrl(endpoint, preset.garment_url));
    setErrorMsg(null);
    if (preset.cached_output_url) {
      setActiveOutputUrl(resolveMediaAssetUrl(endpoint, preset.cached_output_url));
      setMetrics(preset.cached_metrics);
    } else {
      setActiveOutputUrl("");
    }
  }

  function selectSwapPreset(preset: SwapPreset) {
    stopCamera();
    setInputSource("video");
    setSelectedPresetId(preset.id);
    setTargetPresetId(preset.id);
    setVideoFile(null);
    setTargetImageFile(null);
    setActiveInputUrl(resolveMediaAssetUrl(endpoint, preset.input_url));
    setActiveTargetImageUrl(resolveMediaAssetUrl(endpoint, preset.ref_url));
    setErrorMsg(null);
    const cachedOut = preset.cached_outputs?.[resolutionKey];
    if (cachedOut) {
      setActiveOutputUrl(resolveMediaAssetUrl(endpoint, cachedOut));
      setMetrics(preset.cached_metrics?.[resolutionKey] ?? null);
    } else {
      setActiveOutputUrl("");
    }
  }

  function syncReplay() {
    const videos = [previewVideoRef.current, compareSrcVideoRef.current, outputVideoRef.current];
    for (const v of videos) {
      if (v && !v.srcObject && v.src) {
        v.currentTime = 0;
        void v.play().catch(() => {});
      }
    }
  }

  async function handleRun() {
    if (running) return;
    const effectiveVideo = inputSource === "camera" ? recordedClip : videoFile;
    const hasVideo = Boolean(effectiveVideo || (inputSource === "video" && selectedPresetId));
    const hasTarget = Boolean(targetImageFile || targetPresetId);
    if (!hasVideo || !hasTarget) {
      setErrorMsg(cc.needInputAndTarget);
      return;
    }

    setRunning(true);
    setErrorMsg(null);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const form = new FormData();
      form.append("model", selectedModelId);
      form.append("resolution", resolutionKey);
      form.append("vsr", vsr);
      form.append("upscale", String(dims.scale));
      form.append("use_cached", "0");

      if (effectiveVideo) {
        form.append("video", effectiveVideo);
      } else if (selectedPresetId) {
        form.append("preset_id", selectedPresetId);
      }

      if (mode === "tryon") {
        if (targetImageFile) form.append("garment", targetImageFile);
        else if (targetPresetId) form.append("garment_preset_id", targetPresetId);
        if (prompt.trim()) form.append("prompt", prompt.trim());

        const data = await runTryOnJob(endpoint, form, controller.signal);
        setActiveInputUrl(resolveMediaAssetUrl(endpoint, data.input_url));
        setActiveTargetImageUrl(resolveMediaAssetUrl(endpoint, data.garment_url));
        setActiveOutputUrl(`${resolveMediaAssetUrl(endpoint, data.output_url)}?t=${Date.now()}`);
        setMetrics(data.metrics);
      } else {
        if (targetImageFile) form.append("ref", targetImageFile);
        else if (targetPresetId) form.append("ref_preset_id", targetPresetId);

        const data = await runSwapJob(endpoint, form, controller.signal);
        setActiveInputUrl(resolveMediaAssetUrl(endpoint, data.input_url));
        setActiveTargetImageUrl(resolveMediaAssetUrl(endpoint, data.ref_url));
        setActiveOutputUrl(`${resolveMediaAssetUrl(endpoint, data.output_url)}?t=${Date.now()}`);
        setMetrics(data.metrics);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      abortRef.current = null;
      setRunning(false);
    }
  }

  function handleCancelRun() {
    abortRef.current?.abort();
  }

  const fpsVal = metrics?.steady_fps;
  const vramVal = metrics?.vram_used_gib;
  const outputSpecText = `${dims.outputWidth} × ${dims.outputHeight}${
    vsr !== "off" ? ` · NanoVSR ${dims.scale}×` : zh ? " · 原生" : " · Native"
  }`;

  const tryonPresets = tryonStatus?.presets ?? [];
  const swapPresets = swapStatus?.presets ?? [];

  return (
    <div className="live-page-scroll lc-scroll">
      <div className="live-layout edit-workspace-layout">
        {/* Left column: Model -> Input Video/Camera + Preview -> Target Garment/Person -> Output Size & VSR */}
        <div className="live-column">
          {/* Card 1: Model Selection + Input Source + Input Preview */}
          <section className="demo-card">
            <div className="edit-card-head">
              <h2>
                {mode === "tryon" ? <Shirt size={15} className="accent-icon" /> : <Users size={15} className="accent-icon" />}
                <span>{mc.modelCard}</span>
              </h2>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span className={`lc-badge ${backendAvailable ? "success" : "warning"}`}>
                  {backendAvailable ? cc.engineReady : cc.engineStandby}
                </span>
                <button
                  type="button"
                  className="demo-btn demo-btn-quiet demo-btn-icon"
                  disabled={statusLoading}
                  title={cc.refreshStatus}
                  onClick={() => void loadStatus()}
                >
                  <RefreshCw size={12} className={statusLoading ? "spin" : ""} />
                </button>
              </div>
            </div>

            {/* 1. Model selection (single model currently, extensible select) */}
            <label className="demo-field">
              <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <Cpu size={12} />
                {mc.modelLabel}
              </span>
              <select
                data-edit-model
                value={selectedModelId}
                disabled={running}
                onChange={(e) => setSelectedModelId(e.target.value)}
              >
                {modelOptions.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
            </label>
            <p className="demo-note" style={{ marginTop: 4 }}>
              {zh ? defaultModels[0].subtitle_zh : defaultModels[0].subtitle_en}
            </p>

            {/* 2. Target Video or Live Camera switch */}
            <div className="demo-field" style={{ marginTop: 12 }}>
              <span>{cc.inputLabel}</span>
              <div className="demo-segmented" role="group" aria-label={cc.inputLabel}>
                <button
                  type="button"
                  data-input-mode="video"
                  aria-pressed={inputSource === "video"}
                  disabled={running}
                  onClick={() => {
                    stopCamera();
                    setInputSource("video");
                  }}
                >
                  <Film size={13} />
                  <span>{cc.tabVideo}</span>
                </button>
                <button
                  type="button"
                  data-input-mode="camera"
                  aria-pressed={inputSource === "camera"}
                  disabled={running}
                  onClick={() => {
                    setInputSource("camera");
                    if (!cameraActive && !cameraOpening) {
                      void openCamera();
                    }
                  }}
                >
                  <Camera size={13} />
                  <span>{cc.tabCamera}</span>
                </button>
              </div>
            </div>

            {inputSource === "video" ? (
              <div style={{ marginTop: 10 }}>
                <input
                  ref={videoPickerRef}
                  type="file"
                  accept="video/*"
                  hidden
                  onChange={(e) => {
                    handleSelectVideoFile(e.target.files?.[0] || null);
                    e.target.value = "";
                  }}
                />
                <div className="demo-row">
                  <button
                    type="button"
                    className="demo-btn demo-btn-quiet"
                    disabled={running}
                    onClick={() => videoPickerRef.current?.click()}
                  >
                    <Upload size={14} />
                    <span>{videoFile ? cc.reselectVideo : cc.uploadVideo}</span>
                  </button>
                  {videoFile && (
                    <button
                      type="button"
                      className="demo-btn demo-btn-quiet"
                      disabled={running}
                      onClick={() => handleSelectVideoFile(null)}
                    >
                      <X size={13} />
                      <span>{cc.clear}</span>
                    </button>
                  )}
                </div>
                <p className="demo-note" style={{ marginTop: 6, overflowWrap: "anywhere" }}>
                  {videoFile ? videoFile.name : cc.videoHint}
                </p>

                {/* Optional backend presets if connected to wearact_live / loxi_live */}
                {mode === "tryon" && tryonPresets.length > 0 && (
                  <div className="edit-preset-row">
                    {tryonPresets.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className="edit-preset-chip"
                        data-active={selectedPresetId === p.id && !videoFile}
                        onClick={() => selectTryOnPreset(p)}
                      >
                        <img src={resolveMediaAssetUrl(endpoint, p.garment_url)} alt={p.id} />
                        <span>{zh ? p.title_zh : p.title_en}</span>
                      </button>
                    ))}
                  </div>
                )}
                {mode === "swap" && swapPresets.length > 0 && (
                  <div className="edit-preset-row">
                    {swapPresets.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className="edit-preset-chip"
                        data-active={selectedPresetId === p.id && !videoFile}
                        onClick={() => selectSwapPreset(p)}
                      >
                        <img src={resolveMediaAssetUrl(endpoint, p.ref_url)} alt={p.id} />
                        <span>{zh ? p.title_zh : p.title_en}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div style={{ marginTop: 10, display: "flex", flexDirection: "column", gap: 8 }}>
                <div className="demo-row" style={{ flexWrap: "wrap" }}>
                  {!cameraActive ? (
                    <button
                      type="button"
                      className="demo-btn demo-btn-primary"
                      disabled={cameraOpening || running}
                      onClick={() => void openCamera()}
                    >
                      <Camera size={14} />
                      <span>{cameraOpening ? cc.openingCamera : cc.openCamera}</span>
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="demo-btn demo-btn-quiet"
                        disabled={running}
                        onClick={stopCamera}
                      >
                        <CameraOff size={14} />
                        <span>{cc.closeCamera}</span>
                      </button>
                      {mode === "tryon" && tryonStatus?.live_stream_available && (
                        <button
                          type="button"
                          className={liveStreaming ? "demo-btn demo-btn-primary" : "demo-btn demo-btn-primary"}
                          disabled={running || recording || liveConnecting}
                          onClick={liveStreaming ? stopLiveStream : () => void startLiveTryOnStream()}
                        >
                          {liveConnecting ? <Loader2 size={14} className="spin" /> : liveStreaming ? <Square size={13} /> : <Radio size={14} />}
                          <span>
                            {liveConnecting
                              ? cc.startingLiveStream
                              : liveStreaming
                                ? cc.stopLiveStream
                                : cc.startLiveStream}
                          </span>
                        </button>
                      )}
                      <button
                        type="button"
                        className={recording ? "demo-btn demo-btn-primary" : "demo-btn demo-btn-quiet"}
                        disabled={running || liveStreaming || liveConnecting}
                        onClick={recording ? stopRecordingCameraClip : startRecordingCameraClip}
                      >
                        {recording ? <Square size={13} /> : <Video size={14} />}
                        <span>
                          {recording ? `${cc.stopRecord} (${recordSeconds}s)` : cc.recordClip}
                        </span>
                      </button>
                      <button
                        type="button"
                        className="demo-btn demo-btn-quiet"
                        title={cc.mirror}
                        aria-pressed={cameraMirror}
                        onClick={() => setCameraMirror((v) => !v)}
                      >
                        <FlipHorizontal2 size={14} />
                      </button>
                    </>
                  )}
                </div>
                {cameraDevices.length > 1 && (
                  <label className="demo-field">
                    <span>{cc.cameraDevice}</span>
                    <select
                      value={selectedDeviceId}
                      disabled={cameraOpening || recording}
                      onChange={(e) => {
                        setSelectedDeviceId(e.target.value);
                        void openCamera(e.target.value);
                      }}
                    >
                      {cameraDevices.map((dev, idx) => (
                        <option key={dev.deviceId} value={dev.deviceId}>
                          {dev.label || `${cc.cameraDevice} ${idx + 1}`}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {mode === "tryon" && cameraActive && tryonStatus?.live_stream_available && (
                  <p className="demo-note">{cc.liveStreamHint}</p>
                )}
                {recordedClip && (
                  <p className="demo-note" style={{ color: "var(--lc-success)" }}>
                    {cc.recordedClipReady} ({recordedClip.name})
                  </p>
                )}
                {cameraError && (
                  <p className="demo-note demo-error" role="alert">
                    {cameraError}
                  </p>
                )}
              </div>
            )}

            {/* Left-side Input Video / Camera Preview Window */}
            <div className="edit-input-preview" data-input-preview>
              {inputSource === "camera" && cameraActive ? (
                <video
                  ref={previewVideoRef}
                  className={cameraMirror ? "is-mirrored" : undefined}
                  autoPlay
                  playsInline
                  muted
                />
              ) : inputSource === "video" && activeInputUrl ? (
                <video
                  ref={previewVideoRef}
                  src={activeInputUrl}
                  autoPlay
                  loop
                  playsInline
                  muted
                  controls
                />
              ) : (
                <div className="edit-input-placeholder">
                  {inputSource === "camera" ? <Camera size={22} /> : <Film size={22} />}
                  <span>
                    {inputSource === "camera" ? cc.previewEmptyCamera : cc.previewEmptyVideo}
                  </span>
                </div>
              )}

              <div className="demo-badge top">
                <span className={`dot ${cameraActive || activeInputUrl ? "active" : ""}`} />
                <span>
                  {inputSource === "camera"
                    ? recording
                      ? `${cc.recording} · ${recordSeconds}s`
                      : cc.previewCameraBadge
                    : cc.previewVideoBadge}
                </span>
              </div>

              {activeTargetImageUrl && (
                <div className="edit-target-pip" title={mc.targetLabel}>
                  <img src={activeTargetImageUrl} alt={mc.targetBadge} />
                  <span>{mc.targetBadge}</span>
                </div>
              )}
            </div>
          </section>

          {/* Card 2: Target Garment / Character Image + Output Size & VSR + Run */}
          <section className="demo-card">
            <h2>
              <SlidersHorizontal size={15} className="accent-icon" />
              <span>{mc.targetCard}</span>
            </h2>

            {/* 3. Target Garment / Target Person Image */}
            <div className="demo-portrait-row">
              <div
                className="demo-portrait-thumb edit-target-thumb"
                onClick={() => !running && targetPickerRef.current?.click()}
                title={mc.uploadTarget}
              >
                {activeTargetImageUrl ? (
                  <img src={activeTargetImageUrl} alt={mc.targetLabel} />
                ) : (
                  <div className="edit-thumb-empty">
                    <ImageIcon size={20} />
                  </div>
                )}
              </div>

              <div className="demo-portrait-actions">
                <input
                  ref={targetPickerRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    handleSelectTargetImage(e.target.files?.[0] || null);
                    e.target.value = "";
                  }}
                />
                <div className="demo-row">
                  <button
                    type="button"
                    className="demo-btn demo-btn-quiet"
                    disabled={running}
                    onClick={() => targetPickerRef.current?.click()}
                  >
                    <Upload size={14} />
                    <span>{targetImageFile ? mc.reselectTarget : mc.uploadTarget}</span>
                  </button>
                  {targetImageFile && (
                    <button
                      type="button"
                      className="demo-btn demo-btn-quiet"
                      disabled={running}
                      onClick={() => handleSelectTargetImage(null)}
                    >
                      <X size={13} />
                    </button>
                  )}
                </div>
                <p className="demo-note" style={{ overflowWrap: "anywhere" }}>
                  {targetImageFile ? targetImageFile.name : mc.targetHint}
                </p>
              </div>
            </div>

            {mode === "tryon" && (
              <label className="demo-field" style={{ marginTop: 10 }}>
                <span>{mc.promptLabel}</span>
                <textarea
                  className="edit-prompt-input"
                  rows={2}
                  value={prompt}
                  disabled={running}
                  placeholder={mc.promptPlaceholder}
                  onChange={(e) => setPrompt(e.target.value)}
                />
              </label>
            )}

            {/* 4. Output Size & VSR selection */}
            <div className="demo-field-row" style={{ marginTop: 12 }}>
              <label className="demo-field">
                <span>{cc.outputSizeLabel}</span>
                <select
                  data-edit-size
                  value={resolutionKey}
                  disabled={running}
                  onChange={(e) => setResolutionKey(e.target.value)}
                >
                  {resolutions.map((spec) => (
                    <option key={spec.key} value={spec.key}>
                      {zh ? spec.label_zh : spec.label_en}
                    </option>
                  ))}
                </select>
              </label>

              <label className="demo-field">
                <span>{cc.vsrLabel}</span>
                <select
                  data-edit-vsr
                  value={vsr}
                  disabled={running}
                  onChange={(e) => setVsr(e.target.value as VsrOption)}
                >
                  <option value="off">{cc.vsrOff}</option>
                  <option value="nanovsr-2x">{cc.vsr2x}</option>
                  <option value="nanovsr-4x">{cc.vsr4x}</option>
                </select>
              </label>
            </div>

            <div className="portrait-output" style={{ marginTop: 8 }}>
              <span className="demo-note" style={{ margin: 0 }}>
                {cc.actualOutput}: <b>{outputSpecText}</b>
              </span>
              {vsr !== "off" && vsrAvailable === false && onOpenSettings && (
                <button
                  type="button"
                  className="demo-btn demo-btn-quiet"
                  style={{ padding: "2px 8px", fontSize: 11.5 }}
                  onClick={() => onOpenSettings("models")}
                >
                  {cc.goModels}
                </button>
              )}
            </div>
            {vsr !== "off" && vsrAvailable === false && (
              <p className="demo-note" style={{ marginTop: 4 }}>
                {cc.vsrNotInstalled}
              </p>
            )}

            {/* Run / Cancel controls */}
            <div className="demo-row" style={{ marginTop: 12 }}>
              <button
                type="button"
                className="demo-btn demo-btn-primary demo-btn-wide"
                data-edit-run
                disabled={running}
                onClick={() => void handleRun()}
              >
                {running ? <Loader2 size={15} className="spin" /> : <Sparkles size={15} />}
                <span>{running ? mc.runningAction : mc.runAction}</span>
              </button>
              {running && (
                <button
                  type="button"
                  className="demo-btn demo-btn-quiet"
                  onClick={handleCancelRun}
                >
                  <Square size={13} />
                  <span>{cc.cancel}</span>
                </button>
              )}
            </div>

            {!backendAvailable && statusObj !== null && (
              <div className="video-model-notice warn" style={{ marginTop: 10 }}>
                <span>{mc.notConfigured}</span>
                {onOpenSettings && (
                  <button
                    type="button"
                    className="demo-btn demo-btn-quiet"
                    style={{ padding: "3px 9px", fontSize: 11.5 }}
                    onClick={() => onOpenSettings("engine")}
                  >
                    {cc.goEngineSettings}
                  </button>
                )}
              </div>
            )}

            {errorMsg && (
              <p className="demo-note demo-error" role="alert" style={{ marginTop: 8 }}>
                {errorMsg}
              </p>
            )}
          </section>
        </div>

        {/* Right column: Live Real-Time Result Stage + Telemetry */}
        <div className="live-preview edit-preview-column">
          <div className="edit-stage-toolbar">
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="edit-stage-heading">{mc.resultTitle}</span>
              <span className="lc-badge neutral">{outputSpecText}</span>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              {liveStreaming && (
                <button
                  type="button"
                  className="demo-btn demo-btn-quiet"
                  onClick={openObsCleanFeed}
                >
                  <ExternalLink size={14} />
                  <span>{cc.popoutObs}</span>
                </button>
              )}
              <button
                type="button"
                className="demo-btn demo-btn-quiet"
                aria-pressed={compareMode}
                onClick={() => setCompareMode((v) => !v)}
              >
                <Columns2 size={14} />
                <span>{cc.compareToggle}</span>
              </button>
              <button
                type="button"
                className="demo-btn demo-btn-quiet"
                disabled={!activeOutputUrl && !activeInputUrl}
                onClick={syncReplay}
              >
                <Play size={14} />
                <span>{cc.syncReplay}</span>
              </button>
            </div>
          </div>

          <section className={compareMode ? "edit-stage-dual" : "demo-stage edit-result-stage"}>
            {compareMode && (
              <div className="edit-stage-pane">
                {inputSource === "camera" && cameraActive ? (
                  <video
                    ref={compareSrcVideoRef}
                    className={cameraMirror ? "is-mirrored" : undefined}
                    autoPlay
                    playsInline
                    muted
                  />
                ) : activeInputUrl ? (
                  <video
                    ref={compareSrcVideoRef}
                    src={activeInputUrl}
                    autoPlay
                    loop
                    playsInline
                    muted
                  />
                ) : (
                  <div className="edit-stage-placeholder">
                    <Film size={24} />
                    <span>{cc.previewEmptyVideo}</span>
                  </div>
                )}
                <div className="demo-badge top">{cc.sourceTag}</div>
              </div>
            )}

            <div className="edit-stage-pane main" data-result-stage>
              {liveStreaming || liveConnecting ? (
                <canvas
                  ref={liveCanvasRef}
                  style={{ width: "100%", height: "100%", objectFit: "contain", background: "#000" }}
                />
              ) : activeOutputUrl ? (
                <video
                  ref={outputVideoRef}
                  src={activeOutputUrl}
                  autoPlay
                  loop
                  playsInline
                  muted
                  controls
                />
              ) : (
                <div className="edit-stage-placeholder">
                  {running ? (
                    <>
                      <Loader2 size={28} className="spin" />
                      <span>{mc.runningAction}</span>
                    </>
                  ) : (
                    <>
                      {mode === "tryon" ? <Shirt size={28} /> : <Users size={28} />}
                      <span>{mc.waitingStage}</span>
                    </>
                  )}
                </div>
              )}

              {(running && activeOutputUrl) || liveConnecting ? (
                <div className="edit-running-overlay">
                  <Loader2 size={26} className="spin" />
                  <span>{liveConnecting ? cc.startingLiveStream : mc.runningAction}</span>
                </div>
              ) : null}

              <div className="demo-badge top">
                <span className={`dot ${activeOutputUrl || running || liveStreaming ? "active" : ""}`} />
                <span>
                  {liveStreaming
                    ? cc.liveStreamBadge(fpsVal)
                    : activeOutputUrl
                      ? mc.liveBadge(fpsVal)
                      : mc.readyBadge}
                </span>
              </div>

              <div className="demo-badge bottom">
                <span>{outputSpecText}</span>
                <em>
                  {fpsVal ? `${fpsVal.toFixed(1)} fps` : mc.defaultFps} ·{" "}
                  {vramVal ? `${vramVal.toFixed(1)} GiB` : mc.defaultVram}
                </em>
              </div>
            </div>
          </section>

          {/* Collapsible Telemetry Card matching LiveWorkspace */}
          <section className={`demo-card demo-collapsible ${telemetryOpen ? "is-open" : ""}`} style={{ marginTop: 14 }}>
            <button
              type="button"
              className="demo-card-toggle"
              aria-expanded={telemetryOpen}
              onClick={() => setTelemetryOpen((v) => !v)}
            >
              <ChevronRight className="caret" size={14} />
              <Gauge size={15} className="accent-icon" />
              <span className="toggle-title">{cc.telemetryTitle}</span>
              <span className="hint">
                {metrics?.gpu || defaultModels[0].name} · {fpsVal ? `${fpsVal.toFixed(1)} fps` : mc.defaultFps}
              </span>
            </button>

            {telemetryOpen && (
              <div className="demo-card-body">
                <div className="edit-telemetry-grid">
                  <div>
                    <span>{cc.engineName}</span>
                    <b>{modelOptions.find((m) => m.id === selectedModelId)?.name ?? defaultModels[0].name}</b>
                  </div>
                  <div>
                    <span>{cc.steadyFps}</span>
                    <b>{fpsVal ? `${fpsVal.toFixed(2)} fps` : mc.defaultFps}</b>
                  </div>
                  <div>
                    <span>{cc.e2eFps}</span>
                    <b>{metrics?.e2e_fps ? `${metrics.e2e_fps.toFixed(2)} fps` : "—"}</b>
                  </div>
                  <div>
                    <span>{cc.vram}</span>
                    <b>{vramVal ? `${vramVal.toFixed(2)} GiB` : mc.defaultVram}</b>
                  </div>
                  <div>
                    <span>{mc.chunkLabel}</span>
                    <b>{metrics?.mean_steady_ms ? `${metrics.mean_steady_ms.toFixed(0)} ms` : mc.defaultChunk}</b>
                  </div>
                  <div>
                    <span>{cc.totalTime}</span>
                    <b>{metrics?.total_s ? `${metrics.total_s.toFixed(2)} s` : mc.defaultTotal}</b>
                  </div>
                  <div>
                    <span>{cc.outputSpec}</span>
                    <b>{outputSpecText}</b>
                  </div>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
