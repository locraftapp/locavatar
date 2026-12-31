import { useEffect, useRef, useState } from 'react';
import { Columns2, ExternalLink, FileAudio, Gauge, Play, Sparkles, Upload, UserRound } from 'lucide-react';

type Language = 'zh' | 'en';
type JoiProfileKey = 'full36_nanovsr' | 'recavsr720' | 'sr528' | 'h3only352';

export type JoiMetrics = {
  gpu?: string;
  engine?: string;
  profile?: string;
  quantization?: string;
  sr?: string;
  physical_layers?: number;
  output_size?: [number, number];
  frames?: number;
  steady_fps?: number;
  e2e_fps?: number;
  ttff_s?: number;
  peak_vram_gib?: number;
  board_peak_vram_gib?: number;
  wall_total_s?: number;
};

export type JoiPreset = {
  id: string;
  group: string;
  group_zh: string;
  group_en: string;
  title_zh: string;
  title_en: string;
  aspect: string;
  official_res: string;
  image_url: string;
  audio_url: string;
  official_url: string;
  source_url: string;
  prompt: string;
  cached_outputs: Record<string, string>;
  cached_metrics: Record<string, JoiMetrics>;
};

export type JoiQuickPrompt = {
  id: string;
  label_zh: string;
  label_en: string;
  prompt: string;
};

export type JoiStatus = {
  available: boolean;
  busy: boolean;
  engine_name: string;
  hf_pack_url?: string;
  upstream_url: string;
  github_url: string;
  demo_site_url: string;
  compare_report_url: string;
  tiers_report_url?: string;
  model_root: string;
  weights: {
    core_ok: boolean;
    quicksr_ok: boolean;
    vae_ok: boolean;
    qwen_vision_ok: boolean;
    layers_ok: boolean;
    layer_count: number;
    recavsr_ok: boolean;
    upload_ready: boolean;
  };
  gpu: {
    name?: string;
    compute_cap?: string;
    used_mib?: number;
    free_mib?: number;
    total_mib?: number;
    util_pct?: number;
  };
  profiles: { id: JoiProfileKey; label_zh: string; label_en: string; ready: boolean }[];
  quick_prompts: JoiQuickPrompt[];
  presets: JoiPreset[];
  last_metrics: JoiMetrics | null;
};

const joiCopy = {
  zh: {
    presetsTitle: '官方示例 · joi.qq.com（12 组）',
    uploadPortrait: '上传人像图',
    uploadAudio: '上传驱动语音',
    profileLabel: '推理档位',
    audioLabel: '驱动语音',
    audioOn: '语音口型同步（默认原音）',
    audioOff: '静音动作驱动',
    promptLabel: '动作 / 表情 / 特效提示词（源自 docs/prompts.md）',
    runBtn: '运行 Joi C1-Avatar Turbo',
    running: '正在编码并实时流式生成…',
    telemetryTitle: 'Joi C1-Avatar Turbo 实测状态',
    steadyFps: '稳态帧率',
    ttff: '首窗延迟',
    vram: '峰值显存',
    outSize: '输出分辨率',
    showOfficial: '官方原片对比',
    showInput: '参考图 & 音频',
    inputLabel: '参考首帧 + 驱动音频',
    localLabel: 'LocAvatar · Joi Turbo',
    officialLabel: '官方参考 (joi.qq.com)',
    reportBtn: '6 旗舰报告',
    tiersBtn: '540p/720p 四档对照',
    syncPlay: '同步重播',
    notReady: 'Joi C1-Avatar Turbo 权重或 Python 3.11 依赖尚未完全就绪（正在下载/转换中）。',
    gpuBusyHint: (used: number, total: number) =>
      `当前 GPU 已被其他任务占用（已用 ${used} / ${total} MiB），可先预览官网原片与输入素材，待空闲后点击生成。`,
    pendingOutput: '已加载官方首帧、8s 驱动语音与官网参考视频；待 GPU 空闲后点击左侧「运行 Joi C1-Avatar Turbo」即可出片对比。',
  },
  en: {
    presetsTitle: 'Official Examples · joi.qq.com (12 Cases)',
    uploadPortrait: 'Upload Portrait',
    uploadAudio: 'Upload Audio',
    profileLabel: 'Profile',
    audioLabel: 'Driving Speech',
    audioOn: 'Audio Lip-Sync (Original Audio)',
    audioOff: 'Silent Motion Only',
    promptLabel: 'Motion / Expression / VFX Prompt (from docs/prompts.md)',
    runBtn: 'Run Joi C1-Avatar Turbo',
    running: 'Encoding & streaming generation…',
    telemetryTitle: 'Joi C1-Avatar Turbo Telemetry',
    steadyFps: 'Steady FPS',
    ttff: 'TTFF',
    vram: 'Peak VRAM',
    outSize: 'Output Size',
    showOfficial: 'Compare Official',
    showInput: 'Reference & Audio',
    inputLabel: 'Reference Portrait + Audio',
    localLabel: 'LocAvatar · Joi Turbo',
    officialLabel: 'Official (joi.qq.com)',
    reportBtn: '6-Case Report',
    tiersBtn: '540p/720p Tiers',
    syncPlay: 'Sync Replay',
    notReady: 'Joi C1-Avatar Turbo weights or Python 3.11 runtime are still preparing.',
    gpuBusyHint: (used: number, total: number) =>
      `GPU is currently occupied (${used} / ${total} MiB used). Preview official clips now and run generation once GPU is free.`,
    pendingOutput: 'Official opening portrait, 8s speech audio, and reference clip loaded. Click Run once GPU is free.',
  },
};

export function JoiPanel({ uiLang }: { uiLang: Language }) {
  const t = joiCopy[uiLang];
  const [status, setStatus] = useState<JoiStatus | null>(null);
  const [selectedId, setSelectedId] = useState<string>('');
  const [profile, setProfile] = useState<JoiProfileKey>('sr528');
  const [useAudio, setUseAudio] = useState<boolean>(true);
  const [prompt, setPrompt] = useState<string>('');

  const [customImage, setCustomImage] = useState<File | null>(null);
  const [customImageUrl, setCustomImageUrl] = useState<string>('');
  const [customAudio, setCustomAudio] = useState<File | null>(null);
  const [customAudioUrl, setCustomAudioUrl] = useState<string>('');

  const [activeOutputUrl, setActiveOutputUrl] = useState<string>('');
  const [metrics, setMetrics] = useState<JoiMetrics | null>(null);
  const [showInput, setShowInput] = useState<boolean>(true);
  const [showOfficial, setShowOfficial] = useState<boolean>(true);
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string>('');

  const imgPicker = useRef<HTMLInputElement>(null);
  const audPicker = useRef<HTMLInputElement>(null);
  const outPlayer = useRef<HTMLVideoElement>(null);
  const offPlayer = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    let alive = true;
    fetch('/api/joi/status')
      .then(r => (r.ok ? r.json() : Promise.reject(new Error('joi status failed'))))
      .then((data: JoiStatus) => {
        if (!alive) return;
        setStatus(data);
        if (data.presets.length > 0) {
          const first = data.presets[0];
          setSelectedId(first.id);
          setPrompt(first.prompt);
          const initProf: JoiProfileKey = first.cached_outputs?.sr528
            ? 'sr528'
            : first.cached_outputs?.recavsr720
              ? 'recavsr720'
              : 'full36_nanovsr';
          setProfile(initProf);
          setActiveOutputUrl(first.cached_outputs?.[initProf] || '');
          setMetrics(first.cached_metrics?.[initProf] || data.last_metrics || null);
        }
      })
      .catch(e => alive && setError(String(e)));
    return () => {
      alive = false;
    };
  }, []);

  const currentPreset = status?.presets.find(p => p.id === selectedId) || null;

  function selectPreset(p: JoiPreset) {
    setSelectedId(p.id);
    setPrompt(p.prompt);
    setCustomImage(null);
    setCustomAudio(null);
    if (customImageUrl) {
      URL.revokeObjectURL(customImageUrl);
      setCustomImageUrl('');
    }
    if (customAudioUrl) {
      URL.revokeObjectURL(customAudioUrl);
      setCustomAudioUrl('');
    }
    setActiveOutputUrl(p.cached_outputs?.[profile] || '');
    setMetrics(p.cached_metrics?.[profile] || null);
    setError('');
  }

  function changeProfile(next: JoiProfileKey) {
    setProfile(next);
    if (currentPreset && !customImage && !customAudio) {
      setActiveOutputUrl(currentPreset.cached_outputs?.[next] || '');
      setMetrics(currentPreset.cached_metrics?.[next] || null);
    }
  }

  async function runGeneration() {
    setRunning(true);
    setError('');
    try {
      const form = new FormData();
      if (selectedId) form.append('preset_id', selectedId);
      form.append('profile', profile);
      form.append('use_audio', useAudio ? 'true' : 'false');
      form.append('prompt', prompt);
      if (customImage) form.append('image', customImage);
      if (customAudio) form.append('audio', customAudio);
      const res = await fetch('/api/joi/generate', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      setActiveOutputUrl(data.video_url || '');
      setMetrics(data.metrics || null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }

  function syncReplay() {
    const vids = [outPlayer.current, offPlayer.current].filter((v): v is HTMLVideoElement => Boolean(v));
    vids.forEach((v, idx) => {
      v.currentTime = 0;
      v.muted = idx !== 0;
      v.play().catch(() => {});
    });
  }

  const portraitSrc = customImageUrl || currentPreset?.image_url || '';
  const audioSrc = customAudioUrl || currentPreset?.audio_url || '';
  const officialSrc = customImage ? '' : (currentPreset?.official_url || '');
  const stageAspect =
    currentPreset?.aspect === '1:1'
      ? '1 / 1'
      : currentPreset?.aspect === '16:9'
        ? '16 / 9'
        : '9 / 16';
  const gpuBusy = Boolean(status?.gpu?.free_mib !== undefined && status.gpu.free_mib < 17500);
  const colCount = (showInput ? 1 : 0) + 1 + (showOfficial && officialSrc ? 1 : 0);

  return (
    <div className="live-layout tryon-layout">
      <div className="live-column">
        <section className="card">
          <h2>
            <Sparkles size={15} />
            {t.presetsTitle}
            <span style={{ marginLeft: 'auto', display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {status?.tiers_report_url && (
                <a
                  href={status.tiers_report_url}
                  target="_blank"
                  rel="noreferrer"
                  className="hint"
                  style={{ color: 'var(--lc-accent)', textDecoration: 'none', fontWeight: 600 }}
                >
                  {t.tiersBtn} ↗
                </a>
              )}
              {status?.compare_report_url && (
                <a
                  href={status.compare_report_url}
                  target="_blank"
                  rel="noreferrer"
                  className="hint"
                  style={{ color: 'var(--lc-accent)', textDecoration: 'none' }}
                >
                  {t.reportBtn} ↗
                </a>
              )}
            </span>
          </h2>
          <div className="tryon-preset-list">
            {(status?.presets || []).map(p => (
              <button
                key={p.id}
                type="button"
                className="tryon-preset-chip"
                data-active={p.id === selectedId && !customImage}
                onClick={() => selectPreset(p)}
              >
                <img src={p.image_url} alt={p.title_en} style={{ objectFit: 'cover' }} />
                <div style={{ minWidth: 0, textAlign: 'left' }}>
                  <b>{uiLang === 'zh' ? p.title_zh : p.title_en}</b>
                  <span>{uiLang === 'zh' ? p.group_zh : p.group_en} · {p.official_res}</span>
                </div>
              </button>
            ))}
          </div>

          <div className="row" style={{ marginTop: 10 }}>
            <input
              ref={imgPicker}
              type="file"
              accept="image/*"
              hidden
              onChange={e => {
                const f = e.target.files?.[0] || null;
                setCustomImage(f);
                if (customImageUrl) URL.revokeObjectURL(customImageUrl);
                setCustomImageUrl(f ? URL.createObjectURL(f) : '');
              }}
            />
            <input
              ref={audPicker}
              type="file"
              accept="audio/*"
              hidden
              onChange={e => {
                const f = e.target.files?.[0] || null;
                setCustomAudio(f);
                if (customAudioUrl) URL.revokeObjectURL(customAudioUrl);
                setCustomAudioUrl(f ? URL.createObjectURL(f) : '');
              }}
            />
            <button type="button" className="btn btn-quiet" onClick={() => imgPicker.current?.click()}>
              <Upload size={14} /> {t.uploadPortrait}
            </button>
            <button type="button" className="btn btn-quiet" onClick={() => audPicker.current?.click()}>
              <FileAudio size={14} /> {t.uploadAudio}
            </button>
          </div>
        </section>

        <section className="card">
          <h2><UserRound size={15} />Joi C1-Avatar Turbo</h2>
          <div className="field-row">
            <label className="field" style={{ gridColumn: '1 / -1' }}>
              <span>{t.profileLabel}</span>
              <select value={profile} onChange={e => changeProfile(e.target.value as JoiProfileKey)}>
                {(status?.profiles || []).map(p => (
                  <option key={p.id} value={p.id} disabled={!p.ready}>
                    {uiLang === 'zh' ? p.label_zh : p.label_en}
                  </option>
                ))}
              </select>
            </label>
            <label className="field" style={{ gridColumn: '1 / -1' }}>
              <span>{t.audioLabel}</span>
              <div className="segmented">
                <button type="button" aria-pressed={useAudio} onClick={() => setUseAudio(true)}>{t.audioOn}</button>
                <button type="button" aria-pressed={!useAudio} onClick={() => setUseAudio(false)}>{t.audioOff}</button>
              </div>
            </label>
          </div>

          <label className="field" style={{ marginTop: 8 }}>
            <span>{t.promptLabel}</span>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 6 }}>
              {(status?.quick_prompts || []).map(q => (
                <button
                  key={q.id}
                  type="button"
                  className="btn btn-quiet"
                  style={{ fontSize: 11, padding: '2px 7px' }}
                  onClick={() => setPrompt(q.prompt)}
                >
                  {uiLang === 'zh' ? q.label_zh : q.label_en}
                </button>
              ))}
            </div>
            <textarea
              className="tryon-prompt"
              rows={3}
              value={prompt}
              onChange={e => setPrompt(e.target.value)}
            />
          </label>

          {error && <div className="error" style={{ marginTop: 8 }}>{error}</div>}
          {status && !status.available && (
            <div className="hint" style={{ marginTop: 8 }}>
              {t.notReady} (core={String(status.weights.core_ok)}, vae={String(status.weights.vae_ok)}, qwen_layers={status.weights.layer_count}/50)
            </div>
          )}
          {gpuBusy && status?.gpu?.used_mib !== undefined && status?.gpu?.total_mib !== undefined && (
            <div className="hint" style={{ marginTop: 8, color: '#f59e0b' }}>
              {t.gpuBusyHint(status.gpu.used_mib, status.gpu.total_mib)}
            </div>
          )}

          <button
            type="button"
            className="primary"
            disabled={running || !status?.available || gpuBusy}
            onClick={() => void runGeneration()}
            style={{ width: '100%', marginTop: 10 }}
          >
            <Play size={14} /> {running ? t.running : t.runBtn}
          </button>
        </section>

        <section className="card">
          <h2><Gauge size={15} />{t.telemetryTitle}</h2>
          <div className="tryon-engine-pill">{status?.engine_name || 'Joi C1-Avatar Turbo'}</div>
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
          <div className="tryon-links">
            <a href={status?.hf_pack_url || 'https://huggingface.co/locraftapp/joi-c1-avatar-turbo'} target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> HuggingFace · locraftapp/joi-c1-avatar-turbo (C++/FP8 Pack)
            </a>
            <a href={status?.upstream_url || 'https://huggingface.co/tencent/Joi-C1-Avatar'} target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> Upstream · tencent/Joi-C1-Avatar
            </a>
            <a href={status?.demo_site_url || 'https://joi.qq.com/'} target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> Official Showcase · joi.qq.com
            </a>
          </div>
        </section>
      </div>

      <div className="live-preview">
        <div className="tryon-stage-toolbar">
          <button type="button" className="ghost" aria-pressed={showInput} onClick={() => setShowInput(v => !v)}>
            <Columns2 size={14} /> {t.showInput}
          </button>
          {officialSrc && (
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
          {showInput && (
            <div
              className="tryon-video-card"
              style={{
                aspectRatio: stageAspect,
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                background: '#0b1020',
                padding: 8,
              }}
            >
              <div style={{ position: 'absolute', top: 8, left: 8, zIndex: 2, background: 'rgba(15,23,42,0.82)', color: '#fff', fontSize: 11, fontWeight: 600, padding: '3px 8px', borderRadius: 999 }}>
                {t.inputLabel}
              </div>
              {portraitSrc && (
                <img
                  src={portraitSrc}
                  alt="Reference portrait"
                  style={{ width: '100%', flex: 1, minHeight: 0, objectFit: 'contain', borderRadius: 8 }}
                />
              )}
              {audioSrc && useAudio && (
                <audio key={audioSrc} src={audioSrc} controls style={{ width: '100%', marginTop: 8 }} />
              )}
            </div>
          )}

          <div className="tryon-video-card main" style={{ aspectRatio: stageAspect }}>
            <div style={{ position: 'absolute', top: 8, left: 8, zIndex: 2, background: 'rgba(79,70,229,0.88)', color: '#fff', fontSize: 11, fontWeight: 600, padding: '3px 8px', borderRadius: 999 }}>
              {t.localLabel} · {profile}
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
          </div>

          {showOfficial && officialSrc && (
            <div className="tryon-video-card" style={{ aspectRatio: stageAspect }}>
              <div style={{ position: 'absolute', top: 8, left: 8, zIndex: 2, background: 'rgba(16,185,129,0.85)', color: '#fff', fontSize: 11, fontWeight: 600, padding: '3px 8px', borderRadius: 999 }}>
                {t.officialLabel}
              </div>
              <video
                ref={offPlayer}
                key={officialSrc}
                src={officialSrc}
                controls
                loop
                playsInline
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
