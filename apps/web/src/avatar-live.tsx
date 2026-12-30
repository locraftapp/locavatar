import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ChevronRight, Gauge, Mic, MicOff, MessageSquare, Plus, Square, Trash2, Upload, UserRound, X } from 'lucide-react';
import { LogoMark } from './design/LogoMark';
import { openProxyStream, type DialogueConfig } from './avatar-live-proxy';
import { TryOnPanel } from './tryon-panel';
import { SwapPanel } from './swap-panel';
import { VTuberPanel } from './vtuber-panel';
import './styles/avatar-live.css';

const endpoint = '/api/avatar-live';
const modelsStorageKey = 'locavatar.dialogueModels.v1';
const uiLangStorageKey = 'locavatar.uiLang.v1';

type Language = 'zh' | 'en';
type SizeOption = { key: string; short: number; scale: number };
type VoiceOption = { key: string; name: string; group: string };
type VideoEngineOption = { key: string; name: string };
type SavedModel = DialogueConfig & { id: string; name: string };
type Status = {
  phase: string; error: string | null; languages: Language[]; busy: boolean;
  proxy_origins?: string[]; server_clock_ms?: number; configured_dialogue?: boolean;
  sizes?: SizeOption[]; size?: string; fit?: string;
  avatar_width?: number; avatar_height?: number; output_width?: number; output_height?: number;
  voices?: VoiceOption[]; voice?: string | null;
  video_engines?: VideoEngineOption[]; video_engine?: string;
};
type Event = {
  stage: string; turn?: number; transcript?: string; reply?: string; speculative?: boolean;
  before_endpoint?: boolean; message?: string; speech_end_clock_ms?: number; endpoint_detection_ms?: number;
  dialogue_ms?: number; queued_ms?: number; scheduled_wait_ms?: number; reply_media_time?: number;
  reusing_speculation?: boolean;
  speech_ms?: number; tts_ms?: number; vidu_ms?: number;
  cached?: boolean; first_window_ms?: number; buffered_frames?: number; total_frames?: number; underrun_frames?: number;
  react_wait_ms?: number;
};
type Connection = { microphone: MediaStream; proxy: boolean; close: () => void };
type ReplyTiming = {
  turn: number; speechEndedAt: number; endpointMs: number; replyMediaTime?: number;
  queuedMs?: number; scheduledMs?: number;
};
type StageTimes = {
  speech?: number; dialogue?: number; tts?: number; vidu?: number; firstWindow?: number;
  bufferedFrames?: number; totalFrames?: number; heldFrames?: number; cached?: boolean; react?: number;
};
const emptyDraft: Omit<SavedModel, 'id'> = { name: '', endpoint: '', model: '', api_key: '' };

const copy = {
  zh: {
    appTitle: '实时语音数字人',
    waitingService: '等待本地 WebRTC 服务',
    stages: {
      loading: '正在加载模型', generating_idle: '正在生成待机动作', generating_intro: '正在生成自我介绍',
      generating_quick_replies: '正在预生成常用回复',
      ready: '等待开始对话', connecting: '正在连接', intro: '洛洛正在介绍自己', idle: '等你开口',
      listening: '正在听', endpoint: '正在生成回复', reacting: '洛洛正在想', speaking: '洛洛正在说',
      error: '连接或生成失败', unrecognized: '没听清，请再说一次',
    } as Record<string, string>,
    sizeLabel: (s: SizeOption) => s.scale > 1 ? `短边 ${s.short} ×${s.scale} 超分` : `短边 ${s.short} 原生`,
    portraitTitle: '数字人形象',
    videoEngineLabel: '视频模型',
    switchingEngineNote: '正在切换视频模型并重新预生成…',
    engineSwitchFailed: '切换视频模型失败',
    reselect: '重新选择',
    upload: '上传图片',
    defaultPortraitHint: '默认形象，建议竖向人像。',
    resolutionLabel: '分辨率（短边）',
    fitLabel: '长边处理',
    fitPad: '镜像模糊',
    fitCrop: '居中裁剪',
    fitHint: (output: string) => `等比缩放并 32 对齐，输出 ${output}。`,
    s3LowResHint: '提示：Vidu S3 的 Backbone 在 1/2 尺寸运行，短边 ≤ 480（尤其 288 / 384）时背景可能出现抖动或漂移；低尺寸实时推荐使用 Realita H3，Vidu S3 推荐短边 ≥ 640。',
    applying: '正在应用',
    apply: '应用并重新生成',
    cancel: '取消',
    appliedNote: '已应用，正在重新预生成',
    applyFailed: '应用失败',
    voiceFailed: '音色切换失败',
    cloneVoiceBtn: '克隆声音',
    cloneModalTitle: '声音克隆',
    cloneHint: '上传或录制 1–15 秒清晰单人语音（推荐 5–10 秒），超出 15 秒将自动裁剪前 15 秒。',
    cloneUploadBtn: '上传音频',
    cloneRecordBtn: '麦克风录制',
    cloneStopRecordBtn: (sec: number) => `停止录制 (${sec}s)`,
    cloneStepBtn: '开始克隆',
    cloningBtn: '正在克隆…',
    cloneReadyNote: (sec: number, frames: number) => `克隆完成（已提取 ${sec.toFixed(1)} 秒 / ${frames} 帧声学特征）。可输入文本试听效果：`,
    cloneTestTextLabel: '试听文本',
    cloneTestTextDefault: '你好，这是我刚刚克隆的声音，请多指教。',
    clonePreviewBtn: '试听效果',
    clonePreviewingBtn: '正在合成…',
    cloneNameLabel: '为音色命名',
    cloneNamePlaceholder: '例如：我的声音',
    cloneSaveBtn: '保存并选用',
    cloneSavingBtn: '正在保存…',
    cloneFailed: '声音克隆失败',
    clonePreviewFailed: '试听合成失败',
    dialogTitle: '对话',
    langLabel: '对话语言',
    voiceLabel: '对话音色',
    voiceGender: (group: string) => group === 'custom' ? '克隆' : /female/i.test(group) ? '女' : /male/i.test(group) ? '男' : group,
    loadingOption: '正在加载',
    modelLabel: '对话模型',
    noModel: '不使用模型（内置回复）',
    configModels: '配置模型',
    startDialog: '开始对话',
    connectingBtn: '正在连接',
    unmute: '打开麦克风',
    mute: '静音',
    stop: '结束',
    you: '你',
    avatarName: '洛洛',
    micDisconnected: '尚未连接麦克风',
    micMuted: '麦克风已静音',
    micReady: '可以开口说话',
    micWaiting: '正在等待麦克风音频',
    replyGenerating: '正在生成回复',
    replyListening: '等你说完',
    replyIntro: '正在自我介绍',
    replyIdle: '说一句开始对话',
    stageAria: '数字人画面',
    timingTitle: '时延明细',
    timingHeadline: '说完 → 回复',
    yes: '是',
    pregen: '预生成',
    waiting: '等待中',
    framesUnit: '帧',
    mEarly: '说话时已开始准备回复',
    mGeneratedEarly: '说完前收到首窗',
    mServerPlay: '说完 → 服务端开始播出',
    mAvatarPlay: '说完 → 洛洛开始回复',
    mReact: '说完 → 首个反应',
    mEndpoint: '语音结束检测',
    mSpeech: '用户语音时长',
    mDialogue: '文本回复耗时',
    mTts: '文本转语音耗时（MOSS）',
    mVidu: '视频画面生成耗时',
    mFirstWindow: '视频首窗耗时',
    mBuffered: '开播时已生成帧数',
    mHeld: '续播补帧',
    mQueued: '确认说完 → 音视频入队',
    needHttps: '请使用 localhost 或 HTTPS 打开页面以启用麦克风',
    webrtcClosed: 'WebRTC 连接已断开',
    connectFailed: '无法连接数字人',
    modelModalTitle: '配置对话模型',
    savedModels: '已添加模型',
    noSavedModels: '暂无自定义模型，请填写下方信息添加。',
    useBtn: '选用',
    usingBtn: '当前已选',
    editBtn: '编辑',
    deleteBtn: '删除',
    addModelHeading: '添加 / 编辑模型',
    modelNameLabel: '显示名称（可选）',
    modelNamePlaceholder: '例如：DeepSeek / Qwen',
    endpointLabel: '接口地址（兼容 OpenAI /v1）',
    modelIdLabel: '模型 ID',
    apiKeyLabel: 'API Key（可选）',
    testBtn: '测试接口',
    testingBtn: '正在测试',
    testFailed: '接口测试失败',
    testOk: (ms: number, r: string) => `测试成功 · ${seconds(ms)} · ${r}`,
    saveAndUse: '保存并选用',
    resetDraft: '新建',
    close: '关闭',
  },
  en: {
    appTitle: 'Live Voice Avatar',
    waitingService: 'Waiting for WebRTC service',
    stages: {
      loading: 'Loading model', generating_idle: 'Generating idle loop', generating_intro: 'Generating intro',
      generating_quick_replies: 'Pregenerating replies',
      ready: 'Ready', connecting: 'Connecting', intro: 'Introducing', idle: 'Listening',
      listening: 'Hearing you', endpoint: 'Replying', reacting: 'Thinking', speaking: 'Speaking',
      error: 'Error', unrecognized: 'Could not hear clearly',
    } as Record<string, string>,
    sizeLabel: (s: SizeOption) => s.scale > 1 ? `Short ${s.short} ×${s.scale} SR` : `Short ${s.short} native`,
    portraitTitle: 'Avatar Portrait',
    videoEngineLabel: 'Video Model',
    switchingEngineNote: 'Switching video model, regenerating…',
    engineSwitchFailed: 'Video model switch failed',
    reselect: 'Change',
    upload: 'Upload',
    defaultPortraitHint: 'Default portrait. Vertical works best.',
    resolutionLabel: 'Size (short side)',
    fitLabel: 'Long side fit',
    fitPad: 'Mirror blur',
    fitCrop: 'Center crop',
    fitHint: (output: string) => `Scaled & 32-aligned, output ${output}.`,
    s3LowResHint: 'Note: Vidu S3 runs its Backbone at half size, so short side ≤ 480 (especially 288 / 384) may show background wobble/drift. For low-res real-time use Realita H3; Vidu S3 is most stable at ≥ 640.',
    applying: 'Applying',
    apply: 'Apply & Regenerate',
    cancel: 'Cancel',
    appliedNote: 'Applied, regenerating…',
    applyFailed: 'Apply failed',
    voiceFailed: 'Voice switch failed',
    cloneVoiceBtn: 'Clone Voice',
    cloneModalTitle: 'Voice Cloning',
    cloneHint: 'Upload or record 1–15 s of clear single-speaker speech (5–10 s recommended). Clips over 15 s are automatically trimmed.',
    cloneUploadBtn: 'Upload Audio',
    cloneRecordBtn: 'Record Mic',
    cloneStopRecordBtn: (sec: number) => `Stop (${sec}s)`,
    cloneStepBtn: 'Clone Voice',
    cloningBtn: 'Cloning…',
    cloneReadyNote: (sec: number, frames: number) => `Cloned (${sec.toFixed(1)} s / ${frames} frames). Test with any text below:`,
    cloneTestTextLabel: 'Test Text',
    cloneTestTextDefault: 'Hello! This is my newly cloned voice for the live avatar.',
    clonePreviewBtn: 'Test Voice',
    clonePreviewingBtn: 'Synthesizing…',
    cloneNameLabel: 'Name This Voice',
    cloneNamePlaceholder: 'e.g. My Voice',
    cloneSaveBtn: 'Save & Use',
    cloneSavingBtn: 'Saving…',
    cloneFailed: 'Voice cloning failed',
    clonePreviewFailed: 'Preview synthesis failed',
    dialogTitle: 'Dialogue',
    langLabel: 'Language',
    voiceLabel: 'Voice',
    voiceGender: (group: string) => group === 'custom' ? 'Cloned' : /female/i.test(group) ? 'Female' : /male/i.test(group) ? 'Male' : group,
    loadingOption: 'Loading',
    modelLabel: 'LLM Model',
    noModel: 'No model (built-in replies)',
    configModels: 'Models',
    startDialog: 'Start Dialogue',
    connectingBtn: 'Connecting',
    unmute: 'Unmute',
    mute: 'Mute',
    stop: 'Stop',
    you: 'You',
    avatarName: 'Luo',
    micDisconnected: 'Microphone not connected',
    micMuted: 'Microphone muted',
    micReady: 'Speak anytime',
    micWaiting: 'Waiting for mic audio',
    replyGenerating: 'Generating reply',
    replyListening: 'Listening…',
    replyIntro: 'Introducing…',
    replyIdle: 'Say something to start',
    stageAria: 'Avatar preview',
    timingTitle: 'Latency',
    timingHeadline: 'End → Reply',
    yes: 'Yes',
    pregen: 'Cached',
    waiting: 'Waiting',
    framesUnit: 'frames',
    mEarly: 'Speculative reply started',
    mGeneratedEarly: 'First window before endpoint',
    mServerPlay: 'End → Server playout',
    mAvatarPlay: 'End → Avatar starts speaking',
    mReact: 'End → First reaction',
    mEndpoint: 'Endpoint detection',
    mSpeech: 'User speech duration',
    mDialogue: 'LLM reply time',
    mTts: 'TTS time (MOSS)',
    mVidu: 'Video render time',
    mFirstWindow: 'Video first window',
    mBuffered: 'Buffered frames at start',
    mHeld: 'Underrun held frames',
    mQueued: 'Endpoint → Media queued',
    needHttps: 'Open via localhost or HTTPS to enable microphone',
    webrtcClosed: 'WebRTC disconnected',
    connectFailed: 'Failed to connect',
    modelModalTitle: 'Configure LLM Models',
    savedModels: 'Saved Models',
    noSavedModels: 'No saved models yet. Add one below.',
    useBtn: 'Use',
    usingBtn: 'Active',
    editBtn: 'Edit',
    deleteBtn: 'Delete',
    addModelHeading: 'Add / Edit Model',
    modelNameLabel: 'Display Name (optional)',
    modelNamePlaceholder: 'e.g. DeepSeek / Qwen',
    endpointLabel: 'Base URL (OpenAI /v1 compatible)',
    modelIdLabel: 'Model ID',
    apiKeyLabel: 'API Key (optional)',
    testBtn: 'Test',
    testingBtn: 'Testing',
    testFailed: 'Test failed',
    testOk: (ms: number, r: string) => `OK · ${seconds(ms)} · ${r}`,
    saveAndUse: 'Save & Use',
    resetDraft: 'New',
    close: 'Close',
  },
};

function loadSavedModels(): SavedModel[] {
  try {
    const raw = localStorage.getItem(modelsStorageKey);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function loadUiLang(): Language {
  try {
    return localStorage.getItem(uiLangStorageKey) === 'en' ? 'en' : 'zh';
  } catch {
    return 'zh';
  }
}

function waitForIce(peer: RTCPeerConnection) {
  return new Promise<void>((resolve) => {
    if (peer.iceGatheringState === 'complete') { resolve(); return; }
    const finish = () => {
      clearTimeout(timer);
      peer.removeEventListener('icegatheringstatechange', check);
      resolve();
    };
    const check = () => { if (peer.iceGatheringState === 'complete') finish(); };
    const timer = window.setTimeout(finish, 3000);
    peer.addEventListener('icegatheringstatechange', check);
  });
}

function dispose(connection: Connection) {
  connection.close();
  for (const track of connection.microphone.getTracks()) track.stop();
}

function seconds(milliseconds?: number | null) {
  return milliseconds == null ? '—' : `${(milliseconds / 1000).toFixed(2)} s`;
}

function AvatarLive() {
  const player = useRef<HTMLVideoElement>(null);
  const connection = useRef<Connection | null>(null);
  const activeTurn = useRef<number | undefined>(undefined);
  const clock = useRef<{ offset: number; rtt: number } | null>(null);
  const picker = useRef<HTMLInputElement>(null);
  const adopted = useRef(false);

  const [uiLang, setUiLang] = useState<Language>(loadUiLang);
  const [appMode, setAppMode] = useState<'avatar' | 'tryon' | 'swap' | 'vtuber'>(() => {
    try {
      const m = new URLSearchParams(window.location.search).get('mode');
      return m === 'tryon' ? 'tryon' : m === 'swap' ? 'swap' : m === 'vtuber' ? 'vtuber' : 'avatar';
    } catch { return 'avatar'; }
  });
  const t = copy[uiLang];

  const [status, setStatus] = useState<Status | null>(null);
  const [language, setLanguage] = useState<Language>('zh');
  const [stage, setStage] = useState('');
  const [error, setError] = useState('');
  const [connected, setConnected] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [muted, setMuted] = useState(false);
  const [micReceiving, setMicReceiving] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [reply, setReply] = useState('');
  const [early, setEarly] = useState(false);
  const [generatedEarly, setGeneratedEarly] = useState(false);
  const [delay, setDelay] = useState<number | null>(null);
  const [timing, setTiming] = useState<ReplyTiming | null>(null);
  const [playout, setPlayout] = useState<'waiting' | 'browser' | 'server'>('waiting');
  const [stageTimes, setStageTimes] = useState<StageTimes>({});

  // Multiple LLM models; default selected is '' (no model / built-in replies).
  const [models, setModels] = useState<SavedModel[]>(loadSavedModels);
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [modelsOpen, setModelsOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draft, setDraft] = useState<Omit<SavedModel, 'id'>>(emptyDraft);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ text: string; failed: boolean } | null>(null);
  const [dialogueWarning, setDialogueWarning] = useState('');

  // Portrait draft
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [size, setSize] = useState('');
  const [fit, setFit] = useState('pad');
  const [applying, setApplying] = useState(false);
  const [portraitNote, setPortraitNote] = useState<{ text: string; failed: boolean } | null>(null);
  const [poster, setPoster] = useState(() => `${endpoint}/poster?v=0`);

  // Voice cloning draft
  const [cloneOpen, setCloneOpen] = useState(false);
  const [cloneName, setCloneName] = useState('');
  const [cloneFile, setCloneFile] = useState<File | null>(null);
  const [clonePreviewUrl, setClonePreviewUrl] = useState('');
  const [cloneId, setCloneId] = useState<string | null>(null);
  const [cloneStats, setCloneStats] = useState<{ duration: number; frames: number } | null>(null);
  const [cloneTestText, setCloneTestText] = useState('');
  const [cloneTestAudioUrl, setCloneTestAudioUrl] = useState('');
  const [cloning, setCloning] = useState(false);
  const [previewingClone, setPreviewingClone] = useState(false);
  const [savingClone, setSavingClone] = useState(false);
  const [cloneError, setCloneError] = useState('');
  const [recordingClone, setRecordingClone] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const clonePicker = useRef<HTMLInputElement | null>(null);
  const cloneRecorder = useRef<MediaRecorder | null>(null);
  const cloneRecordTimer = useRef<number | null>(null);

  const activeModel = models.find(item => item.id === selectedModelId) || null;
  const draftComplete = Boolean(draft.endpoint.trim() && draft.model.trim());

  function changeUiLang(next: Language) {
    setUiLang(next);
    try { localStorage.setItem(uiLangStorageKey, next); } catch { /* ignore */ }
  }

  function persistModels(next: SavedModel[]) {
    setModels(next);
    try { localStorage.setItem(modelsStorageKey, JSON.stringify(next)); } catch { /* ignore */ }
  }

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const sentAt = performance.now();
        const response = await fetch(`${endpoint}/status`, { cache: 'no-store' });
        if (!response.ok) throw new Error('offline');
        const current: Status = await response.json();
        if (active) {
          const receivedAt = performance.now();
          const rtt = receivedAt - sentAt;
          if (current.server_clock_ms !== undefined && (!clock.current || rtt < clock.current.rtt)) {
            clock.current = { offset: current.server_clock_ms - (sentAt + receivedAt) / 2, rtt };
          }
          setStatus(current);
          if (current.phase === 'ready' || current.phase === 'error') {
            setPortraitNote(note => (note && !note.failed ? null : note));
          }
          if (current.languages.length === 1) setLanguage(current.languages[0]);
          if (!adopted.current && current.size) {
            adopted.current = true;
            setSize(current.size);
            if (current.fit) setFit(current.fit);
          }
        }
      } catch {
        if (active) setStatus(null);
      }
    };
    void poll();
    const timer = window.setInterval(() => void poll(), 1500);
    return () => {
      active = false;
      clearInterval(timer);
      if (connection.current) dispose(connection.current);
      connection.current = null;
    };
  }, []);

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  useEffect(() => {
    if (!timing) return;
    const video = player.current;
    let frame: number | undefined;
    let completed = false;
    const timer = window.setInterval(update, 100);

    function finish(when: number, source: 'browser' | 'server') {
      completed = true;
      clearInterval(timer);
      setDelay(Math.max(0, when - timing!.speechEndedAt));
      setPlayout(source);
    }

    function update() {
      if (!timing || completed) return;
      const now = performance.now();
      if (timing.replyMediaTime !== undefined && video) {
        if (!video.requestVideoFrameCallback && !video.paused && video.currentTime >= timing.replyMediaTime) {
          finish(now, 'browser');
          return;
        }
      } else if (timing.scheduledMs !== undefined && now >= timing.speechEndedAt + timing.scheduledMs) {
        finish(timing.speechEndedAt + timing.scheduledMs, 'server');
        return;
      }
      setDelay(Math.max(0, now - timing.speechEndedAt));
    }

    if (timing.replyMediaTime !== undefined && video?.requestVideoFrameCallback) {
      const replyMediaTime = timing.replyMediaTime;
      const onFrame: VideoFrameRequestCallback = (_now, metadata) => {
        if (metadata.mediaTime >= replyMediaTime) finish(metadata.expectedDisplayTime, 'browser');
        else frame = video.requestVideoFrameCallback(onFrame);
      };
      frame = video.requestVideoFrameCallback(onFrame);
    }
    update();
    return () => {
      clearInterval(timer);
      if (frame !== undefined) video?.cancelVideoFrameCallback(frame);
    };
  }, [timing]);

  function resetTiming() {
    setDelay(null);
    setTiming(null);
    setPlayout('waiting');
    setStageTimes({});
  }

  function stop() {
    const current = connection.current;
    connection.current = null;
    if (current) dispose(current);
    if (player.current) player.current.srcObject = null;
    setConnected(false);
    setMicReceiving(false);
    setConnecting(false);
    setStage('');
    activeTurn.current = undefined;
    resetTiming();
  }

  function updateDraft(field: keyof Omit<SavedModel, 'id'>, value: string) {
    setDraft(current => ({ ...current, [field]: value }));
    setTestResult(null);
  }

  async function testDialogue() {
    setTesting(true);
    setTestResult(null);
    try {
      const response = await fetch(`${endpoint}/llm/test`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ endpoint: draft.endpoint, model: draft.model, api_key: draft.api_key }),
        signal: AbortSignal.timeout(25000),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || t.testFailed);
      setTestResult({ failed: false, text: t.testOk(result.milliseconds, result.reply) });
    } catch (failure) {
      setTestResult({ failed: true, text: failure instanceof Error ? failure.message : t.testFailed });
    } finally {
      setTesting(false);
    }
  }

  function saveDraftModel() {
    if (!draftComplete) return;
    const id = editingId || `m_${Date.now()}`;
    const saved: SavedModel = {
      id,
      name: draft.name.trim() || draft.model.trim(),
      endpoint: draft.endpoint.trim(),
      model: draft.model.trim(),
      api_key: draft.api_key.trim(),
    };
    const next = editingId ? models.map(m => (m.id === editingId ? saved : m)) : [...models, saved];
    persistModels(next);
    setSelectedModelId(id);
    setEditingId(null);
    setDraft(emptyDraft);
    setTestResult(null);
  }

  function deleteModel(id: string) {
    persistModels(models.filter(m => m.id !== id));
    if (selectedModelId === id) setSelectedModelId('');
    if (editingId === id) { setEditingId(null); setDraft(emptyDraft); }
  }

  function pickPortrait(chosen: File | null) {
    if (!chosen) return;
    setFile(chosen);
    setPreview(current => { if (current) URL.revokeObjectURL(current); return URL.createObjectURL(chosen); });
    setPortraitNote(null);
  }

  async function applyPortrait() {
    setApplying(true);
    setPortraitNote(null);
    stop();
    try {
      const body = new FormData();
      body.set('size', size);
      body.set('fit', fit);
      if (file) body.set('portrait', file, file.name);
      const response = await fetch(`${endpoint}/portrait`, { method: 'POST', body });
      if (!response.ok) throw new Error(await response.text());
      const result: { size?: string; fit?: 'pad' | 'crop'; phase?: string } = await response.json();
      setFile(null);
      setPreview(current => { if (current) URL.revokeObjectURL(current); return ''; });
      setPoster(`${endpoint}/poster?v=${Date.now()}`);
      setStatus(current => current ? {
        ...current,
        ...(result.size !== undefined && { size: result.size }),
        ...(result.fit !== undefined && { fit: result.fit }),
        ...(result.phase !== undefined && { phase: result.phase }),
      } : current);
      setPortraitNote({ failed: false, text: t.appliedNote });
    } catch (failure) {
      setPortraitNote({ failed: true, text: failure instanceof Error ? failure.message : t.applyFailed });
    } finally {
      setApplying(false);
    }
  }

  async function switchVideoEngine(engine: string) {
    if (!engine || engine === status?.video_engine || applying) return;
    setApplying(true);
    setPortraitNote(null);
    stop();
    try {
      const response = await fetch(`${endpoint}/engine`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ engine }),
      });
      if (!response.ok) throw new Error(await response.text());
      const result: { video_engine?: string; phase?: string } = await response.json();
      setStatus(current => current ? {
        ...current,
        video_engine: result.video_engine ?? engine,
        ...(result.phase !== undefined && { phase: result.phase }),
      } : current);
      setPortraitNote({ failed: false, text: t.switchingEngineNote });
    } catch (failure) {
      setPortraitNote({ failed: true, text: failure instanceof Error ? failure.message : t.engineSwitchFailed });
    } finally {
      setApplying(false);
    }
  }

  async function chooseVoice(voice: string) {
    setPortraitNote(null);
    stop();
    try {
      const response = await fetch(`${endpoint}/voice`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ voice }),
      });
      if (!response.ok) throw new Error(await response.text());
      const result: { voice?: string; phase?: string } = await response.json();
      setStatus(current => current ? {
        ...current,
        voice: result.voice ?? voice,
        ...(result.phase !== undefined && { phase: result.phase }),
      } : current);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t.voiceFailed);
    }
  }

  function setCloneAudio(next: File | null) {
    setCloneFile(next);
    setCloneId(null);
    setCloneStats(null);
    setCloneError('');
    setClonePreviewUrl(current => {
      if (current) URL.revokeObjectURL(current);
      return next ? URL.createObjectURL(next) : '';
    });
    setCloneTestAudioUrl(current => {
      if (current) URL.revokeObjectURL(current);
      return '';
    });
    if (next && !cloneName.trim()) {
      setCloneName(next.name.replace(/\.[^.]+$/, '').slice(0, 40));
    }
  }

  function stopCloneRecording() {
    if (cloneRecordTimer.current !== null) {
      window.clearInterval(cloneRecordTimer.current);
      cloneRecordTimer.current = null;
    }
    if (cloneRecorder.current && cloneRecorder.current.state !== 'inactive') {
      cloneRecorder.current.stop();
    }
    setRecordingClone(false);
  }

  async function startCloneRecording() {
    setCloneError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setCloneError(t.needHttps);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks: BlobPart[] = [];
      const recorder = new MediaRecorder(stream);
      cloneRecorder.current = recorder;
      recorder.ondataavailable = event => { if (event.data.size > 0) chunks.push(event.data); };
      recorder.onstop = () => {
        stream.getTracks().forEach(track => track.stop());
        if (chunks.length) {
          const mime = recorder.mimeType || 'audio/webm';
          const ext = mime.includes('mp4') ? 'm4a' : mime.includes('ogg') ? 'ogg' : 'webm';
          const recorded = new File(chunks, `recorded-voice.${ext}`, { type: mime });
          setCloneAudio(recorded);
        }
      };
      recorder.start();
      setRecordingClone(true);
      setRecordSeconds(0);
      const startedAt = Date.now();
      cloneRecordTimer.current = window.setInterval(() => {
        const elapsed = Math.floor((Date.now() - startedAt) / 1000);
        setRecordSeconds(elapsed);
        if (elapsed >= 15) stopCloneRecording();
      }, 250);
    } catch (failure) {
      setCloneError(failure instanceof Error ? failure.message : t.cloneFailed);
    }
  }

  async function encodeCloneVoice() {
    if (!cloneFile || cloning) return;
    setCloning(true);
    setCloneError('');
    try {
      const body = new FormData();
      body.append('audio', cloneFile);
      body.append('preview_only', '1');
      const response = await fetch(`${endpoint}/voice/clone`, { method: 'POST', body });
      if (!response.ok) throw new Error(await response.text());
      const result: { clone_id: string; duration_s: number; frames: number } = await response.json();
      setCloneId(result.clone_id);
      setCloneStats({ duration: result.duration_s, frames: result.frames });
      if (!cloneTestText.trim()) setCloneTestText(t.cloneTestTextDefault);
    } catch (failure) {
      setCloneError(failure instanceof Error ? failure.message : t.cloneFailed);
    } finally {
      setCloning(false);
    }
  }

  async function previewCloneVoice() {
    if (!cloneId || !cloneTestText.trim() || previewingClone) return;
    setPreviewingClone(true);
    setCloneError('');
    try {
      const response = await fetch(`${endpoint}/voice/preview`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clone_id: cloneId, text: cloneTestText.trim() }),
      });
      if (!response.ok) throw new Error(await response.text());
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      setCloneTestAudioUrl(current => {
        if (current) URL.revokeObjectURL(current);
        return url;
      });
    } catch (failure) {
      setCloneError(failure instanceof Error ? failure.message : t.clonePreviewFailed);
    } finally {
      setPreviewingClone(false);
    }
  }

  async function saveCloneVoice() {
    if (!cloneId || savingClone) return;
    setSavingClone(true);
    setCloneError('');
    stop();
    try {
      const response = await fetch(`${endpoint}/voice/save`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clone_id: cloneId, name: cloneName.trim() }),
      });
      if (!response.ok) throw new Error(await response.text());
      const result: { voice?: string; voices?: VoiceOption[]; phase?: string } = await response.json();
      setStatus(current => current ? {
        ...current,
        ...(result.voices !== undefined && { voices: result.voices }),
        ...(result.voice !== undefined && { voice: result.voice }),
        ...(result.phase !== undefined && { phase: result.phase }),
      } : current);
      setCloneOpen(false);
      setCloneName('');
      setCloneAudio(null);
    } catch (failure) {
      setCloneError(failure instanceof Error ? failure.message : t.cloneFailed);
    } finally {
      setSavingClone(false);
    }
  }

  function onEvent(event: Event) {
    if (event.stage === 'mic_receiving') setMicReceiving(true);
    if (event.stage === 'listening') {
      activeTurn.current = event.turn;
      setTranscript('');
      setReply('');
      setDialogueWarning('');
      setEarly(false);
      setGeneratedEarly(false);
      resetTiming();
    }
    if (event.turn !== undefined && event.turn !== activeTurn.current) return;
    if (event.transcript !== undefined) setTranscript(event.transcript);
    if (event.reply !== undefined) setReply(event.reply);
    if (event.stage === 'generating' && event.speculative) setEarly(true);
    if (event.before_endpoint) setGeneratedEarly(true);
    const { speech_ms: speech, dialogue_ms: dialogue, tts_ms: tts, vidu_ms: vidu,
      first_window_ms: firstWindow, buffered_frames: bufferedFrames, total_frames: totalFrames,
      underrun_frames: heldFrames, cached, react_wait_ms: react } = event;
    if (speech !== undefined || dialogue !== undefined || tts !== undefined || vidu !== undefined ||
      firstWindow !== undefined || bufferedFrames !== undefined || react !== undefined) {
      setStageTimes(current => ({ ...current,
        ...(speech !== undefined && { speech }), ...(dialogue !== undefined && { dialogue }),
        ...(tts !== undefined && { tts }), ...(vidu !== undefined && { vidu }),
        ...(firstWindow !== undefined && { firstWindow }), ...(bufferedFrames !== undefined && { bufferedFrames }),
        ...(totalFrames !== undefined && { totalFrames }), ...(heldFrames !== undefined && { heldFrames }),
        ...(cached !== undefined && { cached }), ...(react !== undefined && { react }),
      }));
    }
    if (event.stage === 'endpoint' && event.turn !== undefined && event.endpoint_detection_ms !== undefined) {
      const speechEndedAt = event.speech_end_clock_ms !== undefined && clock.current
        ? event.speech_end_clock_ms - clock.current.offset
        : performance.now() - event.endpoint_detection_ms;
      setTiming({ turn: event.turn, speechEndedAt, endpointMs: event.endpoint_detection_ms });
      if (event.reusing_speculation === false) {
        setEarly(false);
        setGeneratedEarly(false);
      }
    }
    if (event.stage === 'speaking' && event.turn !== undefined) {
      const turnNumber = event.turn;
      setTiming(current => {
        if (!current || current.turn !== turnNumber) return current;
        const replyMediaTime = event.reply_media_time;
        if (replyMediaTime !== undefined && player.current && !player.current.paused &&
            player.current.currentTime >= replyMediaTime) {
          setDelay(Math.max(0, performance.now() - current.speechEndedAt));
          setPlayout('browser');
          return { ...current, replyMediaTime, queuedMs: event.queued_ms };
        }
        return {
          ...current, replyMediaTime, queuedMs: event.queued_ms,
          scheduledMs: event.queued_ms !== undefined && event.scheduled_wait_ms !== undefined
            ? event.queued_ms + event.scheduled_wait_ms : undefined,
        };
      });
    }
    if (event.stage === 'dialogue_warning' && event.message) setDialogueWarning(event.message);
    if (event.stage === 'error' && event.message) setError(event.message);
    if (event.stage === 'idle' && player.current) {
      setTiming(null);
    }
    if (t.stages[event.stage] && (event.stage !== 'speaking' || !connection.current?.proxy)) setStage(event.stage);
  }

  async function connect() {
    setError('');
    setDialogueWarning('');
    setConnecting(true);
    setStage('connecting');
    setMuted(false);
    setTranscript('');
    setReply('');
    setEarly(false);
    setGeneratedEarly(false);
    resetTiming();
    const llm: DialogueConfig | null = activeModel
      ? { endpoint: activeModel.endpoint, model: activeModel.model, api_key: activeModel.api_key }
      : null;
    let audio: AudioContext | undefined;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error(t.needHttps);
      if (status?.proxy_origins?.includes(location.origin)) {
        audio = new AudioContext();
        void audio.resume().catch(() => {});
      }
      const microphone = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true }, video: false });
      const current: Connection = { microphone, proxy: Boolean(audio && player.current), close: () => {} };
      connection.current = current;
      if (audio && player.current) {
        const context = audio;
        current.close = () => { void context.close(); };
        const closeStream = await openProxyStream({
          endpoint, language, dialogue: llm, audio: context, microphone, player: player.current,
          onMessage: message => { if (connection.current === current) onEvent(JSON.parse(message)); },
          onConnected: () => { setConnected(true); setConnecting(false); },
          onError: message => { stop(); setError(message); },
        });
        if (connection.current !== current) closeStream?.();
        else current.close = () => { closeStream?.(); void context.close(); };
        return;
      }
      const peer = new RTCPeerConnection({ iceServers: [] });
      const channel = peer.createDataChannel('avatar');
      current.close = () => {
        if (channel.readyState === 'open') channel.send('close');
        peer.close();
      };
      const incoming = new MediaStream();
      peer.ontrack = (event) => {
        incoming.addTrack(event.track);
        if (player.current) {
          player.current.srcObject = incoming;
          void player.current.play().catch(() => {});
        }
      };
      peer.onconnectionstatechange = () => {
        if (connection.current !== current) return;
        if (peer.connectionState === 'connected') { setConnected(true); setConnecting(false); }
        if (['failed', 'closed'].includes(peer.connectionState)) {
          stop();
          setError(t.webrtcClosed);
        }
      };
      channel.onmessage = (message) => { if (connection.current === current) onEvent(JSON.parse(message.data)); };
      for (const track of microphone.getAudioTracks()) peer.addTrack(track, microphone);
      peer.addTransceiver('video', { direction: 'recvonly' });
      await peer.setLocalDescription(await peer.createOffer());
      await waitForIce(peer);
      const response = await fetch(`${endpoint}/offer`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sdp: peer.localDescription?.sdp, type: peer.localDescription?.type, language, llm }),
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) throw new Error(await response.text());
      await peer.setRemoteDescription(await response.json());
    } catch (failure) {
      if (!connection.current && audio && audio.state !== 'closed') void audio.close();
      stop();
      setError(failure instanceof Error ? failure.message : t.connectFailed);
    }
  }

  const visualStage = (stage === 'endpoint' || stage === 'reacting') && playout !== 'waiting' ? 'speaking' : stage;
  const phase = visualStage || status?.phase || '';
  const label = t.stages[phase] || t.waitingService;
  const ready = status?.phase === 'ready';
  const canConnect = ready && !status.busy && !connecting && !connected && !applying;
  const chipState = !status || status.phase === 'error' || error ? 'error' : connected ? 'live' : ready ? 'idle' : 'busy';
  const micLabel = !connected ? t.micDisconnected : muted ? t.micMuted : micReceiving ? t.micReady : t.micWaiting;
  const replyLabel = stage === 'endpoint' || stage === 'reacting'
    ? t.replyGenerating : stage === 'listening' ? t.replyListening : stage === 'intro' ? t.replyIntro : t.replyIdle;
  const sizes = status?.sizes || [];
  const videoEngines = status?.video_engines || [];
  const activeVideoEngine = status?.video_engine || '';
  const pending = Boolean(file) || (size && size !== status?.size) || (status?.fit !== undefined && fit !== status.fit);
  const output = status?.output_width ? `${status.output_width} × ${status.output_height}` : '—';
  const voices = status?.voices || [];
  const headline = delay !== null ? `${(delay / 1000).toFixed(2)} s` : '—';

  return <div className="live-shell">
    <header className="live-bar">
      <span className="brand"><LogoMark size={22} /><b>LocAvatar</b></span>
      <span className="divider" />
      <div className="segmented mode-switch" role="group" aria-label="Workspace mode">
        <button type="button" aria-pressed={appMode === 'avatar'} onClick={() => setAppMode('avatar')}>
          {uiLang === 'zh' ? '实时语音数字人' : 'Voice Avatar'}
        </button>
        <button type="button" aria-pressed={appMode === 'tryon'} onClick={() => setAppMode('tryon')}>
          {uiLang === 'zh' ? '实时换衣 · WearAct' : 'Live Try-On · WearAct'}
        </button>
        <button type="button" aria-pressed={appMode === 'swap'} onClick={() => setAppMode('swap')}>
          {uiLang === 'zh' ? '实时换人 · Loxi-Edit' : 'Live Swap · Loxi-Edit'}
        </button>
        <button type="button" aria-pressed={appMode === 'vtuber'} onClick={() => setAppMode('vtuber')}>
          {uiLang === 'zh' ? '实时虚拟主播 · VTuber' : 'Live VTuber · Vidu-S3'}
        </button>
      </div>
      <span className="spacer" />
      <a className="repo-pill" href="https://github.com/locraftapp/locavatar" target="_blank" rel="noreferrer">
        github.com/locraftapp/locavatar
      </a>
      <div className="segmented lang-switch" role="group" aria-label="UI language">
        <button type="button" aria-pressed={uiLang === 'zh'} onClick={() => changeUiLang('zh')}>中文</button>
        <button type="button" aria-pressed={uiLang === 'en'} onClick={() => changeUiLang('en')}>EN</button>
      </div>
      {appMode === 'avatar' ? (
        <span className="chip" data-state={chipState}>{label}</span>
      ) : appMode === 'tryon' ? (
        <span className="chip" data-state="live">WearAct C++/CUDA</span>
      ) : appMode === 'swap' ? (
        <span className="chip" data-state="live">Loxi-Edit C++/CUDA</span>
      ) : (
        <span className="chip" data-state="live">Vidu-S3 VTuber C++/CUDA</span>
      )}
    </header>

    {appMode === 'tryon' ? <TryOnPanel uiLang={uiLang} /> : appMode === 'swap' ? <SwapPanel uiLang={uiLang} /> : appMode === 'vtuber' ? <VTuberPanel uiLang={uiLang} /> : <div className="live-layout">
      <div className="live-column">
        <section className="card">
          <h2><UserRound size={15} />{t.portraitTitle}<span className="hint">{status?.avatar_width ? `${status.avatar_width} × ${status.avatar_height}` : ''}</span></h2>
          <div className="portrait-row">
            <div className="portrait-thumb"><img src={preview || poster} alt={t.portraitTitle} /></div>
            <div>
              <input ref={picker} type="file" accept="image/*" hidden
                onChange={event => pickPortrait(event.target.files?.[0] || null)} />
              <div className="row">
                <button className="btn btn-quiet" disabled={applying} onClick={() => picker.current?.click()}>
                  <Upload size={14} />{file ? t.reselect : t.upload}
                </button>
                <button className="btn btn-primary" disabled={!pending || applying} onClick={() => void applyPortrait()}>
                  {applying ? t.applying : t.apply}
                </button>
                {pending && !applying && <button className="btn btn-quiet" onClick={() => {
                  setFile(null);
                  setPreview(current => { if (current) URL.revokeObjectURL(current); return ''; });
                  setSize(status?.size || '');
                  setFit(status?.fit || 'pad');
                }}>{t.cancel}</button>}
              </div>
              <p className="portrait-note">{file ? file.name : t.defaultPortraitHint}</p>
            </div>
          </div>
          <div className="field-row" style={{ marginTop: 8 }}>
            {videoEngines.length > 0 && <div className="field" style={{ gridColumn: '1 / -1' }}>
              <span>{t.videoEngineLabel}</span>
              <div className="segmented">
                {videoEngines.map(option => (
                  <button
                    key={option.key}
                    type="button"
                    aria-pressed={activeVideoEngine === option.key}
                    disabled={applying || connecting}
                    onClick={() => void switchVideoEngine(option.key)}
                  >
                    {option.name}
                  </button>
                ))}
              </div>
            </div>}
            <label className="field">
              <span>{t.resolutionLabel}</span>
              <select value={size} disabled={applying || !sizes.length} onChange={event => setSize(event.target.value)}>
                {sizes.map(option => <option key={option.key} value={option.key}>{t.sizeLabel(option)}</option>)}
              </select>
            </label>
            <div className="field">
              <span>{t.fitLabel}</span>
              <div className="segmented">
                <button type="button" aria-pressed={fit === 'pad'} disabled={applying} onClick={() => setFit('pad')}>{t.fitPad}</button>
                <button type="button" aria-pressed={fit === 'crop'} disabled={applying} onClick={() => setFit('crop')}>{t.fitCrop}</button>
              </div>
            </div>
          </div>
          <p className="portrait-note" style={{ marginTop: 6 }}>{t.fitHint(output)}</p>
          {activeVideoEngine === 'vidu-s3' && (sizes.find(option => option.key === size)?.short ?? 0) > 0 &&
            (sizes.find(option => option.key === size)?.short ?? 0) <= 480 && (
              <p className="portrait-note" style={{ marginTop: 4 }}>{t.s3LowResHint}</p>
            )}
          {portraitNote && <p className={portraitNote.failed ? 'live-note error' : 'live-note ok'} role="status">{portraitNote.text}</p>}
        </section>

        <section className="card">
          <h2><MessageSquare size={15} />{t.dialogTitle}</h2>
          <div className="field-row">
            <label className="field">
              <span>{t.langLabel}</span>
              <select value={language} disabled={connected || connecting} onChange={event => setLanguage(event.target.value as Language)}>
                {(status?.languages || ['zh', 'en']).map(option => (
                  <option value={option} key={option}>{option === 'zh' ? '普通话' : 'English'}</option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>{t.voiceLabel}</span>
              <div className="model-row">
                <select value={status?.voice || ''} disabled={!voices.length || !ready || connected || connecting}
                  onChange={event => void chooseVoice(event.target.value)}>
                  {voices.length ? voices.map(voice => {
                    const gender = voice.group ? t.voiceGender(voice.group) : '';
                    return <option key={voice.key} value={voice.key}>
                      {gender ? `${voice.name}（${gender}）` : voice.name}
                    </option>;
                  }) : <option value="">{t.loadingOption}</option>}
                </select>
                <button type="button" className="btn btn-quiet" disabled={!ready || connected || connecting}
                  onClick={() => { setCloneError(''); setCloneOpen(true); }}>
                  <Plus size={14} />{t.cloneVoiceBtn}
                </button>
              </div>
            </label>
          </div>

          <label className="field" style={{ marginTop: 8 }}>
            <span>{t.modelLabel}</span>
            <div className="model-row">
              <select value={selectedModelId} disabled={connected || connecting}
                onChange={event => setSelectedModelId(event.target.value)}>
                <option value="">{t.noModel}</option>
                {models.map(item => (
                  <option key={item.id} value={item.id}>{item.name || item.model}</option>
                ))}
              </select>
              <button type="button" className="btn btn-quiet" onClick={() => setModelsOpen(true)}>
                <Plus size={14} />{t.configModels}
              </button>
            </div>
          </label>

          <div className="row" style={{ marginTop: 8 }}>
            {connected ? <>
              <button className="btn btn-primary" onClick={() => {
                for (const track of connection.current?.microphone.getAudioTracks() || []) track.enabled = muted;
                setMuted(!muted);
              }}>{muted ? <MicOff size={15} /> : <Mic size={15} />}{muted ? t.unmute : t.mute}</button>
              <button className="btn btn-quiet" onClick={stop}><Square size={13} />{t.stop}</button>
            </> : <button className="btn btn-primary btn-wide" onClick={() => void connect()} disabled={!canConnect}>
              <Mic size={15} />{connecting ? t.connectingBtn : t.startDialog}
            </button>}
          </div>
          {(error || status?.error) && <p className="live-note error" role="alert">{error || status?.error}</p>}
          {dialogueWarning && <p className="live-note error" role="status">{dialogueWarning}</p>}
          <div className="live-dialog" aria-live="polite" style={{ marginTop: 8 }}>
            <div><span>{t.you}</span><p className={transcript ? undefined : 'placeholder'}>{transcript || (stage === 'unrecognized' ? t.stages.unrecognized : micLabel)}</p></div>
            <div><span>{t.avatarName}</span><p className={reply ? undefined : 'placeholder'}>{reply || replyLabel}</p></div>
          </div>
        </section>
      </div>

      <div className="live-preview">
        <section className="live-stage" aria-label={t.stageAria}>
          <video ref={player} poster={poster} playsInline autoPlay
            style={status?.output_width ? { aspectRatio: `${status.output_width} / ${status.output_height}` } : undefined}
            onClick={() => void player.current?.play().catch(() => {})} />
          <div className="live-badge top"><span className={connected ? 'dot active' : 'dot'} />{label}</div>
          <div className="live-badge bottom">{output}<em>24 fps</em></div>
        </section>

        <details className="live-log">
          <summary>
            <ChevronRight className="caret" size={14} />
            <Gauge size={14} />{t.timingTitle}
            <span className="headline">{t.timingHeadline} {headline}</span>
          </summary>
          <dl className="live-metrics">
            <div><dt>{t.mEarly}</dt><dd>{early ? t.yes : '—'}</dd></div>
            <div><dt>{t.mGeneratedEarly}</dt><dd>{generatedEarly ? t.yes : '—'}</dd></div>
            <div><dt>{playout === 'server' ? t.mServerPlay : t.mAvatarPlay}</dt><dd>{seconds(delay)}{delay !== null && playout === 'waiting' ? ` · ${t.waiting}` : ''}</dd></div>
            <div><dt>{t.mReact}</dt><dd>{seconds(stageTimes.react)}</dd></div>
            <div><dt>{t.mEndpoint}</dt><dd>{seconds(timing?.endpointMs)}</dd></div>
            <div><dt>{t.mSpeech}</dt><dd>{seconds(stageTimes.speech)}</dd></div>
            <div><dt>{t.mDialogue}</dt><dd>{seconds(stageTimes.dialogue)}</dd></div>
            <div><dt>{t.mTts}</dt><dd>{stageTimes.cached ? t.pregen : seconds(stageTimes.tts)}</dd></div>
            <div><dt>{t.mVidu}</dt><dd>{stageTimes.cached ? t.pregen : seconds(stageTimes.vidu)}</dd></div>
            <div><dt>{t.mFirstWindow}</dt><dd>{stageTimes.cached ? t.pregen : seconds(stageTimes.firstWindow)}</dd></div>
            <div><dt>{t.mBuffered}</dt><dd>{stageTimes.bufferedFrames === undefined ? '—' : `${stageTimes.bufferedFrames} / ${stageTimes.totalFrames}`}</dd></div>
            <div><dt>{t.mHeld}</dt><dd>{stageTimes.heldFrames === undefined ? '—' : `${stageTimes.heldFrames} ${t.framesUnit}`}</dd></div>
            <div><dt>{t.mQueued}</dt><dd>{seconds(timing?.queuedMs)}</dd></div>
          </dl>
        </details>
      </div>
    </div>}

    {cloneOpen && <div className="sheet-backdrop" role="dialog" aria-modal="true" aria-label={t.cloneModalTitle}
      onClick={event => { if (event.target === event.currentTarget && !cloning && !savingClone) { stopCloneRecording(); setCloneOpen(false); } }}>
      <div className="sheet">
        <header>
          <h2>{t.cloneModalTitle}</h2>
          <button className="icon-btn" aria-label={t.close} disabled={cloning || savingClone}
            onClick={() => { stopCloneRecording(); setCloneOpen(false); }}><X size={16} /></button>
        </header>
        <div>
          <section className="card">
            <p className="portrait-note" style={{ marginBottom: 10 }}>{t.cloneHint}</p>
            <input ref={clonePicker} type="file" accept="audio/*,video/*" hidden
              onChange={event => setCloneAudio(event.target.files?.[0] || null)} />
            <div className="row">
              <button type="button" className="btn btn-quiet" disabled={cloning || savingClone || recordingClone}
                onClick={() => clonePicker.current?.click()}>
                <Upload size={14} />{t.cloneUploadBtn}
              </button>
              {recordingClone ? (
                <button type="button" className="btn btn-primary" onClick={stopCloneRecording}>
                  <Square size={13} />{t.cloneStopRecordBtn(recordSeconds)}
                </button>
              ) : (
                <button type="button" className="btn btn-quiet" disabled={cloning || savingClone}
                  onClick={() => void startCloneRecording()}>
                  <Mic size={14} />{t.cloneRecordBtn}
                </button>
              )}
              <button type="button" className="btn btn-primary" disabled={!cloneFile || cloning || savingClone || recordingClone}
                onClick={() => void encodeCloneVoice()}>
                {cloning ? t.cloningBtn : t.cloneStepBtn}
              </button>
            </div>
            {cloneFile && <p className="portrait-note" style={{ marginTop: 8 }}>{cloneFile.name}</p>}
            {clonePreviewUrl && <audio controls src={clonePreviewUrl} style={{ width: '100%', marginTop: 8 }} />}
          </section>

          {cloneId && cloneStats && (
            <section className="card">
              <p className="live-note ok" style={{ marginBottom: 10 }}>{t.cloneReadyNote(cloneStats.duration, cloneStats.frames)}</p>
              <label className="field"><span>{t.cloneTestTextLabel}</span>
                <input type="text" value={cloneTestText} maxLength={200} disabled={previewingClone || savingClone}
                  onChange={event => setCloneTestText(event.target.value)} /></label>
              <div className="row" style={{ marginTop: 8 }}>
                <button type="button" className="btn btn-quiet" disabled={!cloneTestText.trim() || previewingClone || savingClone}
                  onClick={() => void previewCloneVoice()}>
                  {previewingClone ? t.clonePreviewingBtn : t.clonePreviewBtn}
                </button>
              </div>
              {cloneTestAudioUrl && <audio controls autoPlay src={cloneTestAudioUrl} style={{ width: '100%', marginTop: 8 }} />}

              <label className="field" style={{ marginTop: 12 }}><span>{t.cloneNameLabel}</span>
                <input type="text" placeholder={t.cloneNamePlaceholder} value={cloneName} maxLength={40} disabled={savingClone}
                  onChange={event => setCloneName(event.target.value)} /></label>
              <div className="row" style={{ marginTop: 10 }}>
                <button type="button" className="btn btn-primary" disabled={savingClone}
                  onClick={() => void saveCloneVoice()}>
                  {savingClone ? t.cloneSavingBtn : t.cloneSaveBtn}
                </button>
                <button type="button" className="btn btn-quiet" disabled={savingClone}
                  onClick={() => { stopCloneRecording(); setCloneOpen(false); }}>{t.cancel}</button>
              </div>
            </section>
          )}
          {cloneError && <p role="alert" className="live-note error">{cloneError}</p>}
        </div>
      </div>
    </div>}

    {modelsOpen && <div className="sheet-backdrop" role="dialog" aria-modal="true" aria-label={t.modelModalTitle}
      onClick={event => { if (event.target === event.currentTarget) setModelsOpen(false); }}>
      <div className="sheet">
        <header>
          <h2>{t.modelModalTitle}</h2>
          <button className="icon-btn" aria-label={t.close} onClick={() => setModelsOpen(false)}><X size={16} /></button>
        </header>
        <div>
          <section className="card">
            <h2>{t.savedModels}</h2>
            {models.length ? <div className="model-list">
              {models.map(item => (
                <div className="model-item" key={item.id} data-active={selectedModelId === item.id}>
                  <div className="info">
                    <b>{item.name || item.model}</b>
                    <span>{item.model} · {item.endpoint}</span>
                  </div>
                  <button type="button" className="btn btn-quiet" disabled={connected || connecting}
                    onClick={() => setSelectedModelId(selectedModelId === item.id ? '' : item.id)}>
                    {selectedModelId === item.id ? t.usingBtn : t.useBtn}
                  </button>
                  <button type="button" className="btn btn-quiet" onClick={() => {
                    setEditingId(item.id);
                    setDraft({ name: item.name, endpoint: item.endpoint, model: item.model, api_key: item.api_key });
                    setTestResult(null);
                  }}>{t.editBtn}</button>
                  <button type="button" className="icon-btn" aria-label={t.deleteBtn} onClick={() => deleteModel(item.id)}>
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}
            </div> : <p>{t.noSavedModels}</p>}
          </section>

          <section className="card">
            <h2>{t.addModelHeading}</h2>
            <fieldset disabled={testing}>
              <label className="field"><span>{t.modelNameLabel}</span>
                <input type="text" placeholder={t.modelNamePlaceholder} value={draft.name} maxLength={64}
                  onChange={event => updateDraft('name', event.target.value)} /></label>
              <label className="field"><span>{t.endpointLabel}</span>
                <input type="url" placeholder="https://api.example.com/v1" value={draft.endpoint} maxLength={1024}
                  onChange={event => updateDraft('endpoint', event.target.value)} /></label>
              <label className="field"><span>{t.modelIdLabel}</span>
                <input type="text" value={draft.model} maxLength={256}
                  onChange={event => updateDraft('model', event.target.value)} /></label>
              <label className="field"><span>{t.apiKeyLabel}</span>
                <input type="password" autoComplete="off" value={draft.api_key} maxLength={2048}
                  onChange={event => updateDraft('api_key', event.target.value)} /></label>
              <div className="row" style={{ marginTop: 4 }}>
                <button type="button" className="btn btn-primary" disabled={!draftComplete} onClick={saveDraftModel}>
                  {t.saveAndUse}
                </button>
                <button type="button" className="btn btn-quiet" disabled={!draftComplete} onClick={() => void testDialogue()}>
                  {testing ? t.testingBtn : t.testBtn}
                </button>
                <button type="button" className="btn btn-quiet"
                  onClick={() => { setEditingId(null); setDraft(emptyDraft); setTestResult(null); }}>{t.resetDraft}</button>
              </div>
            </fieldset>
            {testResult && <p role="status" className={testResult.failed ? 'live-note error' : 'live-note ok'}>{testResult.text}</p>}
          </section>
        </div>
      </div>
    </div>}
  </div>;
}

createRoot(document.getElementById('root')!).render(<AvatarLive />);
