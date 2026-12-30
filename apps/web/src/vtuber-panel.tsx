import { useEffect, useRef, useState } from 'react';
import { Columns2, ExternalLink, Film, Gauge, Play, Sparkles, Upload, UserRound } from 'lucide-react';

type Language = 'zh' | 'en';
type VTuberModeKey = 'fast_1x' | 'highres_2x';

export type VTuberMetrics = {
  gpu?: string;
  engine?: string;
  mode?: string;
  audio_driven?: boolean;
  backbone_size?: [number, number];
  output_size?: [number, number];
  frames?: number;
  chunks?: number;
  steady_fps?: number;
  e2e_infer_fps?: number;
  ttff_s?: number;
  infer_total_s?: number;
  wall_total_s?: number;
  peak_vram_gib?: number;
};

export type VTuberPreset = {
  id: string;
  group: string;
  group_zh: string;
  group_en: string;
  title_zh: string;
  title_en: string;
  image_url: string;
  pose_url: string;
  official_url: string;
  default_duration: number;
  prompt: string;
  cached_outputs: Record<string, string>;
  cached_metrics: Record<string, VTuberMetrics>;
};

export type VTuberStatus = {
  available: boolean;
  busy: boolean;
  engine_name: string;
  upstream_url: string;
  compare_report_url: string;
  modes: { id: VTuberModeKey; label_zh: string; label_en: string }[];
  presets: VTuberPreset[];
  last_metrics: VTuberMetrics | null;
};

const vtuberCopy = {
  zh: {
    presetsTitle: '官方 VTuber 动捕示例（10 组）',
    uploadChar: '上传角色图',
    uploadPose: '上传姿态视频',
    modeLabel: '生成档位',
    audioLabel: '口型语音驱动',
    audioOff: '静态口型（极速）',
    audioOn: '跟随姿态音频口型',
    durationLabel: '生成时长',
    promptLabel: '动态提示词（支持直播特效/礼物描述）',
    runBtn: '开始实时 VTuber 生成（C++/CUDA）',
    running: '正在流式生成 VTuber 视频…',
    telemetryTitle: 'C++/CUDA 原生引擎实测性能',
    steadyFps: '稳态帧率',
    ttff: '首窗延迟',
    vram: '峰值显存',
    outSize: '输出分辨率',
    comparePose: '姿态驱动对比',
    showOfficial: '官方参考对比',
    poseLabel: '驱动姿态视频',
    nativeLabel: 'LocAvatar C++/CUDA',
    officialLabel: '官方参考输出',
    reportBtn: '10 组对照报告',
    notReady: 'Vidu-S3-VTuber 原生引擎或量化权重尚未就绪。',
    syncPlay: '同步重播',
    pendingOutput: '当前为预置素材预览，待 GPU 空闲时点击左侧「开始实时 VTuber 生成」即可出片。',
  },
  en: {
    presetsTitle: 'Official VTuber Examples (10 Cases)',
    uploadChar: 'Upload Character',
    uploadPose: 'Upload Pose Video',
    modeLabel: 'Quality Mode',
    audioLabel: 'Audio Lip-Sync',
    audioOff: 'Static (Fastest)',
    audioOn: 'Pose Audio Lip-Sync',
    durationLabel: 'Duration',
    promptLabel: 'Dynamic Prompt (supports live gift/effect prompts)',
    runBtn: 'Generate Live VTuber (C++/CUDA)',
    running: 'Generating VTuber stream…',
    telemetryTitle: 'Native C++/CUDA Engine Telemetry',
    steadyFps: 'Steady FPS',
    ttff: 'TTFF',
    vram: 'Peak VRAM',
    outSize: 'Output Size',
    comparePose: 'Compare Pose',
    showOfficial: 'Compare Official',
    poseLabel: 'Driving Pose Video',
    nativeLabel: 'LocAvatar C++/CUDA',
    officialLabel: 'Official Reference',
    reportBtn: '10-Case Report',
    notReady: 'Vidu-S3-VTuber native engine or quantized bundle is not ready.',
    syncPlay: 'Sync Replay',
    pendingOutput: 'Official inputs & reference loaded. Click Generate on the left once GPU is free.',
  },
};

export function VTuberPanel({ uiLang }: { uiLang: Language }) {
  const t = vtuberCopy[uiLang];
  const [status, setStatus] = useState<VTuberStatus | null>(null);
  const [selectedId, setSelectedId] = useState<string>('');
  const [mode, setMode] = useState<VTuberModeKey>('fast_1x');
  const [audioDriven, setAudioDriven] = useState<boolean>(false);
  const [duration, setDuration] = useState<number>(10);
  const [prompt, setPrompt] = useState<string>('');

  const [customChar, setCustomChar] = useState<File | null>(null);
  const [customCharUrl, setCustomCharUrl] = useState<string>('');
  const [customPose, setCustomPose] = useState<File | null>(null);
  const [customPoseUrl, setCustomPoseUrl] = useState<string>('');

  const [activePoseUrl, setActivePoseUrl] = useState<string>('');
  const [activeOutputUrl, setActiveOutputUrl] = useState<string>('');
  const [activeOfficialUrl, setActiveOfficialUrl] = useState<string>('');
  const [metrics, setMetrics] = useState<VTuberMetrics | null>(null);

  const [comparePose, setComparePose] = useState<boolean>(true);
  const [showOfficial, setShowOfficial] = useState<boolean>(true);
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string>('');

  const charPicker = useRef<HTMLInputElement>(null);
  const posePicker = useRef<HTMLInputElement>(null);
  const posePlayer = useRef<HTMLVideoElement>(null);
  const outPlayer = useRef<HTMLVideoElement>(null);
  const offPlayer = useRef<HTMLVideoElement>(null);

  function applyPreset(p: VTuberPreset, targetMode: VTuberModeKey) {
    setSelectedId(p.id);
    setPrompt(p.prompt);
    setDuration(p.default_duration || 10);
    setCustomChar(null);
    setCustomPose(null);
    setActivePoseUrl(p.pose_url);
    setActiveOfficialUrl(p.official_url);
    const outUrl = p.cached_outputs[targetMode] || p.cached_outputs.fast_1x || p.cached_outputs.highres_2x || '';
    const m = p.cached_metrics[targetMode] || p.cached_metrics.fast_1x || p.cached_metrics.highres_2x || null;
    setActiveOutputUrl(outUrl);
    setMetrics(m);
    setError('');
  }

  useEffect(() => {
    let alive = true;
    fetch('/api/vtuber/status')
      .then(r => (r.ok ? r.json() : Promise.reject(new Error('vtuber status failed'))))
      .then((data: VTuberStatus) => {
        if (!alive) return;
        setStatus(data);
        if (data.presets.length > 0) {
          applyPreset(data.presets[0], 'fast_1x');
        }
      })
      .catch(() => {
        if (alive) setStatus(null);
      });
    return () => { alive = false; };
  }, []);

  const currentPreset = status?.presets.find(p => p.id === selectedId) || null;

  function onChangeMode(nextMode: VTuberModeKey) {
    setMode(nextMode);
    if (currentPreset && !customChar && !customPose) {
      const outUrl = currentPreset.cached_outputs[nextMode] || '';
      const m = currentPreset.cached_metrics[nextMode] || null;
      setActiveOutputUrl(outUrl);
      setMetrics(m);
    }
  }

  function syncReplay() {
    for (const ref of [posePlayer, outPlayer, offPlayer]) {
      const v = ref.current;
      if (v) {
        v.currentTime = 0;
        void v.play().catch(() => {});
      }
    }
  }

  async function runGeneration() {
    if (running || !status?.available) return;
    setRunning(true);
    setError('');
    try {
      const fd = new FormData();
      fd.append('preset_id', selectedId || status.presets[0]?.id || 'ex1_char1_anime');
      fd.append('mode', mode);
      fd.append('audio_driven', audioDriven ? '1' : '0');
      fd.append('duration', String(duration));
      fd.append('prompt', prompt);
      if (customChar) fd.append('image', customChar);
      if (customPose) fd.append('pose_video', customPose);

      const resp = await fetch('/api/vtuber/run', { method: 'POST', body: fd });
      if (!resp.ok) throw new Error(await resp.text());
      const res = await resp.json();
      setActivePoseUrl(res.pose_url);
      setActiveOutputUrl(res.output_url);
      setMetrics(res.metrics || null);
      if (customChar || customPose) setActiveOfficialUrl('');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }

  const charPreview = customCharUrl || currentPreset?.image_url || '';
  const isSquare = currentPreset?.group === 'example_1';
  const colCount = 1 + (comparePose && activePoseUrl ? 1 : 0) + (showOfficial && activeOfficialUrl ? 1 : 0);

  return (
    <div className="live-layout tryon-layout">
      <div className="live-column">
        <section className="card">
          <h2>
            <Sparkles size={15} />
            {t.presetsTitle}
            {status?.compare_report_url && (
              <a
                className="hint"
                href={status.compare_report_url}
                target="_blank"
                rel="noreferrer"
                style={{ marginLeft: 'auto', display: 'inline-flex', alignItems: 'center', gap: 4, color: 'var(--lc-accent)', textDecoration: 'none' }}
              >
                {t.reportBtn} <ExternalLink size={12} />
              </a>
            )}
          </h2>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 6, marginBottom: 10 }}>
            {(status?.presets || []).map((p, idx) => (
              <button
                key={p.id}
                type="button"
                className="tryon-garment-tile"
                data-active={p.id === selectedId}
                onClick={() => applyPreset(p, mode)}
                title={uiLang === 'zh' ? p.title_zh : p.title_en}
                style={{ aspectRatio: '1 / 1', padding: 2, background: 'var(--lc-surface-muted)' }}
              >
                {p.image_url ? (
                  <img
                    src={p.image_url}
                    alt={p.title_en}
                    style={{ width: '100%', height: '100%', objectFit: 'cover', borderRadius: 4 }}
                  />
                ) : (
                  <span style={{ fontSize: 11 }}>{idx + 1}</span>
                )}
              </button>
            ))}
          </div>

          <div className="portrait-row" style={{ marginBottom: 10 }}>
            <div className="portrait-thumb">
              {charPreview ? <img src={charPreview} alt="Character" /> : <UserRound size={24} />}
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6, flex: 1, minWidth: 0 }}>
              <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--lc-text)' }}>
                {currentPreset ? (uiLang === 'zh' ? currentPreset.title_zh : currentPreset.title_en) : '—'}
              </div>
              <div className="hint">
                {currentPreset ? (uiLang === 'zh' ? currentPreset.group_zh : currentPreset.group_en) : ''}
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <input
                  ref={charPicker}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={e => {
                    const f = e.target.files?.[0] || null;
                    setCustomChar(f);
                    if (customCharUrl) URL.revokeObjectURL(customCharUrl);
                    setCustomCharUrl(f ? URL.createObjectURL(f) : '');
                  }}
                />
                <input
                  ref={posePicker}
                  type="file"
                  accept="video/*"
                  hidden
                  onChange={e => {
                    const f = e.target.files?.[0] || null;
                    setCustomPose(f);
                    if (customPoseUrl) URL.revokeObjectURL(customPoseUrl);
                    const u = f ? URL.createObjectURL(f) : '';
                    setCustomPoseUrl(u);
                    if (u) setActivePoseUrl(u);
                  }}
                />
                <button type="button" className="ghost" onClick={() => charPicker.current?.click()}>
                  <Upload size={13} /> {t.uploadChar}
                </button>
                <button type="button" className="ghost" onClick={() => posePicker.current?.click()}>
                  <Film size={13} /> {t.uploadPose}
                </button>
              </div>
            </div>
          </div>

          <label className="field">
            <span>{t.modeLabel}</span>
            <div className="segmented" style={{ width: '100%' }}>
              {(status?.modes || [
                { id: 'fast_1x' as VTuberModeKey, label_zh: '1× 极速流式', label_en: '1× Fast' },
                { id: 'highres_2x' as VTuberModeKey, label_zh: '2× 高清 Refiner', label_en: '2× High-Res' },
              ]).map(m => (
                <button
                  key={m.id}
                  type="button"
                  aria-pressed={mode === m.id}
                  onClick={() => onChangeMode(m.id)}
                  style={{ flex: 1 }}
                >
                  {uiLang === 'zh' ? m.label_zh : m.label_en}
                </button>
              ))}
            </div>
          </label>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 104px', gap: 8, marginTop: 8 }}>
            <label className="field">
              <span>{t.audioLabel}</span>
              <div className="segmented" style={{ width: '100%' }}>
                <button type="button" aria-pressed={!audioDriven} onClick={() => setAudioDriven(false)} style={{ flex: 1 }}>
                  {t.audioOff}
                </button>
                <button type="button" aria-pressed={audioDriven} onClick={() => setAudioDriven(true)} style={{ flex: 1 }}>
                  {t.audioOn}
                </button>
              </div>
            </label>
            <label className="field">
              <span>{t.durationLabel}</span>
              <select value={duration} onChange={e => setDuration(Number(e.target.value))}>
                <option value={5}>5 s</option>
                <option value={10}>10 s</option>
                <option value={15}>15 s</option>
                <option value={30}>30 s</option>
                <option value={66}>66 s</option>
              </select>
            </label>
          </div>

          <label className="field" style={{ marginTop: 8 }}>
            <span>{t.promptLabel}</span>
            <textarea
              className="tryon-prompt"
              rows={3}
              value={prompt}
              onChange={e => setPrompt(e.target.value)}
            />
          </label>

          {error && <div className="error" style={{ marginTop: 8 }}>{error}</div>}
          {!status?.available && <div className="hint" style={{ marginTop: 8 }}>{t.notReady}</div>}

          <button
            type="button"
            className="primary"
            disabled={running || !status?.available}
            onClick={() => void runGeneration()}
            style={{ width: '100%', marginTop: 10 }}
          >
            <Play size={14} /> {running ? t.running : t.runBtn}
          </button>
        </section>

        <section className="card">
          <h2><Gauge size={15} />{t.telemetryTitle}</h2>
          <div className="tryon-engine-pill">{status?.engine_name || 'Vidu-S3-VTuber C++/CUDA'}</div>
          <div className="tryon-kpi-grid">
            <div>
              <span>{t.steadyFps}</span>
              <b>{metrics?.steady_fps ? `${metrics.steady_fps.toFixed(2)} fps` : '—'}</b>
            </div>
            <div>
              <span>{t.ttff}</span>
              <b>{metrics?.ttff_s ? `${metrics.ttff_s.toFixed(2)} s` : '—'}</b>
            </div>
            <div>
              <span>{t.vram}</span>
              <b>{metrics?.peak_vram_gib ? `${metrics.peak_vram_gib.toFixed(2)} GiB` : '—'}</b>
            </div>
            <div>
              <span>{t.outSize}</span>
              <b>{metrics?.output_size ? `${metrics.output_size[0]}×${metrics.output_size[1]}` : '—'}</b>
            </div>
          </div>
          {status?.upstream_url && (
            <div className="tryon-links">
              <a href={status.upstream_url} target="_blank" rel="noreferrer">
                <ExternalLink size={12} /> ModelScope · DiffSynth-Studio/Vidu-S3-VTuber
              </a>
            </div>
          )}
        </section>
      </div>

      <div className="live-preview">
        <div className="tryon-stage-toolbar">
          <button type="button" className="ghost" aria-pressed={comparePose} onClick={() => setComparePose(v => !v)}>
            <Columns2 size={14} /> {t.comparePose}
          </button>
          {activeOfficialUrl && (
            <button type="button" className="ghost" aria-pressed={showOfficial} onClick={() => setShowOfficial(v => !v)}>
              <Columns2 size={14} /> {t.showOfficial}
            </button>
          )}
          <button type="button" className="ghost" onClick={syncReplay}>
            <Play size={14} /> {t.syncPlay}
          </button>
          <span className="tryon-stage-title">
            {currentPreset ? (uiLang === 'zh' ? currentPreset.title_zh : currentPreset.title_en) : ''}
          </span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: `repeat(${colCount}, minmax(0, 1fr))`,
            gap: 10,
            width: '100%',
          }}
        >
          {comparePose && activePoseUrl && (
            <div className="tryon-video-card" style={{ aspectRatio: isSquare ? '1 / 1' : '9 / 16' }}>
              <div style={{ position: 'absolute', top: 8, left: 8, zIndex: 2, background: 'rgba(15,23,42,0.78)', color: '#fff', fontSize: 11, fontWeight: 600, padding: '3px 8px', borderRadius: 999 }}>
                {t.poseLabel}
              </div>
              <video
                ref={posePlayer}
                key={activePoseUrl}
                src={activePoseUrl}
                controls
                loop
                muted
                playsInline
                autoPlay
              />
            </div>
          )}

          <div className="tryon-video-card main" style={{ aspectRatio: isSquare ? '1 / 1' : '9 / 16' }}>
            <div style={{ position: 'absolute', top: 8, left: 8, zIndex: 2, background: 'rgba(79,70,229,0.88)', color: '#fff', fontSize: 11, fontWeight: 600, padding: '3px 8px', borderRadius: 999 }}>
              {t.nativeLabel} {metrics?.output_size ? `· ${metrics.output_size[0]}×${metrics.output_size[1]}` : ''}
            </div>
            {activeOutputUrl ? (
              <video
                ref={outPlayer}
                key={activeOutputUrl}
                src={activeOutputUrl}
                controls
                loop
                playsInline
                autoPlay
              />
            ) : (
              <div className="tryon-placeholder">
                {running ? t.running : t.pendingOutput}
              </div>
            )}
            {charPreview && (
              <div className="tryon-garment-pip" style={{ width: 68, height: 68 }}>
                <img src={charPreview} alt="Character" style={{ objectFit: 'cover', borderRadius: 6 }} />
              </div>
            )}
          </div>

          {showOfficial && activeOfficialUrl && (
            <div className="tryon-video-card" style={{ aspectRatio: isSquare ? '1 / 1' : '9 / 16' }}>
              <div style={{ position: 'absolute', top: 8, left: 8, zIndex: 2, background: 'rgba(15,23,42,0.78)', color: '#fff', fontSize: 11, fontWeight: 600, padding: '3px 8px', borderRadius: 999 }}>
                {t.officialLabel}
              </div>
              <video
                ref={offPlayer}
                key={activeOfficialUrl}
                src={activeOfficialUrl}
                controls
                loop
                muted
                playsInline
                autoPlay
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
