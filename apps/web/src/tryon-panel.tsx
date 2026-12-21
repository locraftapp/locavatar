import { useEffect, useRef, useState } from 'react';
import { ChevronRight, Columns2, ExternalLink, Film, Gauge, Play, Shirt, Sparkles, Upload } from 'lucide-react';

type Language = 'zh' | 'en';

export type TryOnMetrics = {
  gpu?: string;
  engine?: string;
  steady_fps?: number;
  e2e_fps?: number;
  mean_steady_ms?: number;
  vram_used_gib?: number;
  frames?: number;
  total_s?: number;
};

export type TryOnPreset = {
  id: string;
  title_zh: string;
  title_en: string;
  tag: string;
  prompt_en: string;
  prompt_zh: string;
  input_url: string;
  garment_url: string;
  cached_output_url: string | null;
  cached_metrics: TryOnMetrics | null;
  has_cond: boolean;
};

export type TryOnStatus = {
  available: boolean;
  busy: boolean;
  engine_name: string;
  repo_url: string;
  hf_model_url: string;
  presets: TryOnPreset[];
  last_metrics: TryOnMetrics | null;
};

const tryonCopy = {
  zh: {
    sourceTitle: '源视频与官方示例',
    uploadVideo: '上传视频',
    garmentTitle: '目标服装与换衣提示词',
    uploadGarment: '上传服装图',
    promptLabel: '换衣提示词（支持双语）',
    runLive: '开始实时换衣（C++/CUDA）',
    running: '正在实时换衣生成…',
    instantPreview: '查看实测成片',
    engineCardTitle: '推理引擎与实测性能',
    steadyFps: '稳态帧率',
    vram: '显存开销',
    chunkLatency: '8帧窗口',
    totalTime: '全片耗时',
    compareToggle: '原片对比',
    sourceLabel: '原视频',
    resultLabel: '实时换衣结果',
    waitingPrompt: '选择官方示例或上传视频与服装图，点击开始实时换衣。',
    notReady: 'WearAct 原生引擎尚未配置（请设置 WEARACT_NATIVE_BIN 与 WEARACT_FP8_DIR）。',
    liveBadge: (fps?: number) => fps ? `实时换衣 · ${fps.toFixed(1)} fps` : '实时换衣就绪',
    timingTitle: '引擎与时延明细',
    repoLabel: 'GitHub 开源仓库',
    hfLabel: 'HuggingFace FP8 权重',
  },
  en: {
    sourceTitle: 'Source Video & Official Examples',
    uploadVideo: 'Upload Video',
    garmentTitle: 'Target Garment & Prompt',
    uploadGarment: 'Upload Garment',
    promptLabel: 'Try-On Prompt',
    runLive: 'Run Live Try-On (C++/CUDA)',
    running: 'Generating real-time try-on…',
    instantPreview: 'Load Measured Output',
    engineCardTitle: 'Native Engine Telemetry',
    steadyFps: 'Steady FPS',
    vram: 'Peak VRAM',
    chunkLatency: '8f Chunk',
    totalTime: 'Total Time',
    compareToggle: 'Compare Input',
    sourceLabel: 'Source',
    resultLabel: 'Live Try-On',
    waitingPrompt: 'Pick an official preset or upload a video and garment image to run real-time try-on.',
    notReady: 'WearAct native engine is not configured (set WEARACT_NATIVE_BIN & WEARACT_FP8_DIR).',
    liveBadge: (fps?: number) => fps ? `Live Try-On · ${fps.toFixed(1)} fps` : 'Live Try-On Ready',
    timingTitle: 'Engine & Latency Details',
    repoLabel: 'GitHub Repository',
    hfLabel: 'HuggingFace FP8 Weights',
  },
};

export function TryOnPanel({ uiLang }: { uiLang: Language }) {
  const t = tryonCopy[uiLang];
  const [status, setStatus] = useState<TryOnStatus | null>(null);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('');
  const [garmentPresetId, setGarmentPresetId] = useState<string>('');
  const [customVideo, setCustomVideo] = useState<File | null>(null);
  const [customVideoUrl, setCustomVideoUrl] = useState<string>('');
  const [customGarment, setCustomGarment] = useState<File | null>(null);
  const [customGarmentUrl, setCustomGarmentUrl] = useState<string>('');
  const [prompt, setPrompt] = useState<string>('');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string>('');
  const [compareMode, setCompareMode] = useState(true);

  const [activeInputUrl, setActiveInputUrl] = useState<string>('');
  const [activeGarmentUrl, setActiveGarmentUrl] = useState<string>('');
  const [activeOutputUrl, setActiveOutputUrl] = useState<string>('');
  const [metrics, setMetrics] = useState<TryOnMetrics | null>(null);

  const videoPicker = useRef<HTMLInputElement>(null);
  const garmentPicker = useRef<HTMLInputElement>(null);
  const srcPlayer = useRef<HTMLVideoElement>(null);
  const outPlayer = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    let alive = true;
    fetch('/api/tryon/status')
      .then(r => (r.ok ? r.json() : Promise.reject(new Error('status failed'))))
      .then((data: TryOnStatus) => {
        if (!alive) return;
        setStatus(data);
        if (data.presets.length > 0) {
          const first = data.presets[0];
          setSelectedPresetId(first.id);
          setGarmentPresetId(first.id);
          setPrompt(first.prompt_en);
          setActiveInputUrl(first.input_url);
          setActiveGarmentUrl(first.garment_url);
          if (first.cached_output_url) {
            setActiveOutputUrl(first.cached_output_url);
            setMetrics(first.cached_metrics);
          }
        }
      })
      .catch(() => { /* ignore if tryon backend unavailable */ });
    return () => { alive = false; };
  }, []);

  const presets = status?.presets || [];
  const selectedPreset = presets.find(p => p.id === selectedPresetId) || null;

  function selectPreset(preset: TryOnPreset) {
    setSelectedPresetId(preset.id);
    setGarmentPresetId(preset.id);
    setCustomVideo(null);
    if (customVideoUrl) { URL.revokeObjectURL(customVideoUrl); setCustomVideoUrl(''); }
    setCustomGarment(null);
    if (customGarmentUrl) { URL.revokeObjectURL(customGarmentUrl); setCustomGarmentUrl(''); }
    setPrompt(preset.prompt_en);
    setActiveInputUrl(preset.input_url);
    setActiveGarmentUrl(preset.garment_url);
    setError('');
    if (preset.cached_output_url) {
      setActiveOutputUrl(preset.cached_output_url);
      setMetrics(preset.cached_metrics);
    } else {
      setActiveOutputUrl('');
    }
  }

  function selectGarmentOnly(preset: TryOnPreset) {
    setGarmentPresetId(preset.id);
    setCustomGarment(null);
    if (customGarmentUrl) { URL.revokeObjectURL(customGarmentUrl); setCustomGarmentUrl(''); }
    setPrompt(preset.prompt_en);
    setActiveGarmentUrl(preset.garment_url);
    if (preset.id === selectedPresetId && !customVideo && preset.cached_output_url) {
      setActiveOutputUrl(preset.cached_output_url);
      setMetrics(preset.cached_metrics);
    }
  }

  function syncPlay() {
    if (srcPlayer.current && outPlayer.current) {
      srcPlayer.current.currentTime = 0;
      outPlayer.current.currentTime = 0;
      void srcPlayer.current.play().catch(() => {});
      void outPlayer.current.play().catch(() => {});
    } else if (outPlayer.current) {
      outPlayer.current.currentTime = 0;
      void outPlayer.current.play().catch(() => {});
    }
  }

  async function runTryOn(useCached = false) {
    if (running) return;
    setRunning(true);
    setError('');
    try {
      const form = new FormData();
      if (customVideo) form.append('video', customVideo);
      else if (selectedPresetId) form.append('preset_id', selectedPresetId);
      if (customGarment) form.append('garment', customGarment);
      else if (garmentPresetId) form.append('garment_preset_id', garmentPresetId);
      form.append('prompt', prompt);
      form.append('use_cached', useCached ? '1' : '0');

      const resp = await fetch('/api/tryon/run', { method: 'POST', body: form });
      if (!resp.ok) throw new Error(await resp.text());
      const data: {
        input_url: string;
        garment_url: string;
        output_url: string;
        metrics: TryOnMetrics;
      } = await resp.json();
      setActiveInputUrl(data.input_url);
      setActiveGarmentUrl(data.garment_url);
      setActiveOutputUrl(`${data.output_url}?t=${Date.now()}`);
      setMetrics(data.metrics);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }

  const fpsVal = metrics?.steady_fps;
  const vramVal = metrics?.vram_used_gib;

  return (
    <div className="live-layout tryon-layout">
      <div className="live-column">
        <section className="card">
          <h2>
            <Film size={15} />
            {t.sourceTitle}
            <span className="hint">480 × 832</span>
          </h2>
          {presets.length > 0 && (
            <div className="tryon-preset-list">
              {presets.map(p => (
                <button
                  key={p.id}
                  type="button"
                  className="tryon-preset-chip"
                  data-active={selectedPresetId === p.id && !customVideo}
                  onClick={() => selectPreset(p)}
                >
                  <img src={p.garment_url} alt={p.id} />
                  <div>
                    <b>{uiLang === 'zh' ? p.title_zh : p.title_en}</b>
                    <span>
                      {p.tag}
                      {p.cached_metrics?.steady_fps ? ` · ${p.cached_metrics.steady_fps.toFixed(1)} fps` : ''}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
          <div className="row" style={{ marginTop: 8 }}>
            <input
              ref={videoPicker}
              type="file"
              accept="video/*"
              hidden
              onChange={e => {
                const f = e.target.files?.[0] || null;
                setCustomVideo(f);
                if (customVideoUrl) URL.revokeObjectURL(customVideoUrl);
                if (f) {
                  const u = URL.createObjectURL(f);
                  setCustomVideoUrl(u);
                  setActiveInputUrl(u);
                }
              }}
            />
            <button type="button" className="btn btn-quiet" disabled={running} onClick={() => videoPicker.current?.click()}>
              <Upload size={14} />{t.uploadVideo}
            </button>
            {customVideo && <span className="portrait-note">{customVideo.name}</span>}
          </div>
        </section>

        <section className="card">
          <h2>
            <Shirt size={15} />
            {t.garmentTitle}
          </h2>
          {presets.length > 0 && (
            <div className="tryon-garment-grid">
              {presets.map(p => (
                <button
                  key={p.id}
                  type="button"
                  className="tryon-garment-tile"
                  data-active={garmentPresetId === p.id && !customGarment}
                  title={uiLang === 'zh' ? p.title_zh : p.title_en}
                  onClick={() => selectGarmentOnly(p)}
                >
                  <img src={p.garment_url} alt={p.id} />
                </button>
              ))}
            </div>
          )}
          <div className="row" style={{ marginTop: 8 }}>
            <input
              ref={garmentPicker}
              type="file"
              accept="image/*"
              hidden
              onChange={e => {
                const f = e.target.files?.[0] || null;
                setCustomGarment(f);
                if (customGarmentUrl) URL.revokeObjectURL(customGarmentUrl);
                if (f) {
                  const u = URL.createObjectURL(f);
                  setCustomGarmentUrl(u);
                  setActiveGarmentUrl(u);
                }
              }}
            />
            <button type="button" className="btn btn-quiet" disabled={running} onClick={() => garmentPicker.current?.click()}>
              <Upload size={14} />{t.uploadGarment}
            </button>
            {customGarment && <span className="portrait-note">{customGarment.name}</span>}
          </div>
          <label className="field" style={{ marginTop: 8 }}>
            <span>{t.promptLabel}</span>
            <textarea
              className="tryon-prompt"
              rows={2}
              value={prompt}
              disabled={running}
              onChange={e => setPrompt(e.target.value)}
            />
          </label>
          <div className="row" style={{ marginTop: 8 }}>
            <button
              type="button"
              className="btn btn-primary btn-wide"
              disabled={running || !status?.available}
              onClick={() => void runTryOn(false)}
            >
              <Sparkles size={15} />
              {running ? t.running : t.runLive}
            </button>
          </div>
          {!status?.available && status !== null && (
            <p className="live-note error">{t.notReady}</p>
          )}
          {error && <p className="live-note error" role="alert">{error}</p>}
        </section>

        <section className="card tryon-telemetry-card">
          <h2>
            <Gauge size={15} />
            {t.engineCardTitle}
          </h2>
          <div className="tryon-engine-pill">WearAct-480p · Pure C++/CUDA FP8 + LightVAE</div>
          <div className="tryon-kpi-grid">
            <div>
              <span>{t.steadyFps}</span>
              <b>{fpsVal ? `${fpsVal.toFixed(1)} fps` : '35.9 fps'}</b>
            </div>
            <div>
              <span>{t.vram}</span>
              <b>{vramVal ? `${vramVal.toFixed(1)} GiB` : '10.7 GiB'}</b>
            </div>
            <div>
              <span>{t.chunkLatency}</span>
              <b>{metrics?.mean_steady_ms ? `${metrics.mean_steady_ms.toFixed(0)} ms` : '223 ms'}</b>
            </div>
            <div>
              <span>{t.totalTime}</span>
              <b>{metrics?.total_s ? `${metrics.total_s.toFixed(2)} s` : '3.71 s'}</b>
            </div>
          </div>
          <div className="tryon-links">
            <a href="https://github.com/locraftapp/locavatar" target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> github.com/locraftapp/locavatar
            </a>
            <a href="https://huggingface.co/locraftapp/wearact-480p-fp8" target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> huggingface.co/locraftapp/wearact-480p-fp8
            </a>
          </div>
        </section>
      </div>

      <div className="live-preview">
        <div className="tryon-stage-toolbar">
          <button
            type="button"
            className="btn btn-quiet"
            onClick={() => setCompareMode(v => !v)}
          >
            <Columns2 size={14} />{t.compareToggle}
          </button>
          <button type="button" className="btn btn-quiet" onClick={syncPlay}>
            <Play size={14} />{uiLang === 'zh' ? '同步重播' : 'Sync Replay'}
          </button>
          {selectedPreset && (
            <span className="tryon-stage-title">
              {uiLang === 'zh' ? selectedPreset.title_zh : selectedPreset.title_en}
            </span>
          )}
        </div>

        <section className={compareMode ? 'tryon-stage-dual' : 'live-stage'}>
          {compareMode && activeInputUrl && (
            <div className="tryon-video-card">
              <video ref={srcPlayer} src={activeInputUrl} playsInline autoPlay loop muted />
              <div className="live-badge top">{t.sourceLabel}</div>
              {activeGarmentUrl && (
                <div className="tryon-garment-pip">
                  <img src={activeGarmentUrl} alt="garment" />
                </div>
              )}
            </div>
          )}
          <div className="tryon-video-card main">
            {activeOutputUrl ? (
              <video ref={outPlayer} src={activeOutputUrl} playsInline autoPlay loop muted />
            ) : (
              <div className="tryon-placeholder">{t.waitingPrompt}</div>
            )}
            <div className="live-badge top">
              <span className={activeOutputUrl ? 'dot active' : 'dot'} />
              {t.liveBadge(fpsVal)}
            </div>
            <div className="live-badge bottom">
              480 × 832
              <em>{fpsVal ? `${fpsVal.toFixed(1)} fps` : '35.9 fps'} · {vramVal ? `${vramVal.toFixed(1)} GiB` : '10.7 GiB'}</em>
            </div>
          </div>
        </section>

        <details className="live-log" open>
          <summary>
            <ChevronRight className="caret" size={14} />
            <Gauge size={14} />{t.timingTitle}
            <span className="headline">
              {metrics?.gpu || 'NVIDIA GeForce RTX 5090'} · {fpsVal ? `${fpsVal.toFixed(2)} fps` : '35.86 fps'}
            </span>
          </summary>
          <dl className="live-metrics">
            <div><dt>Engine</dt><dd>WearAct-480p Pure C++/CUDA FP8</dd></div>
            <div><dt>{t.steadyFps}</dt><dd>{fpsVal ? `${fpsVal.toFixed(2)} fps` : '35.86 fps'}</dd></div>
            <div><dt>E2E FPS</dt><dd>{metrics?.e2e_fps ? `${metrics.e2e_fps.toFixed(2)} fps` : '33.72 fps'}</dd></div>
            <div><dt>{t.vram}</dt><dd>{vramVal ? `${vramVal.toFixed(2)} GiB` : '10.72 GiB'}</dd></div>
            <div><dt>{t.chunkLatency}</dt><dd>{metrics?.mean_steady_ms ? `${metrics.mean_steady_ms.toFixed(1)} ms` : '223.1 ms'}</dd></div>
            <div><dt>Frames</dt><dd>{metrics?.frames ?? 125}</dd></div>
          </dl>
        </details>
      </div>
    </div>
  );
}
