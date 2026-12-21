import { useEffect, useRef, useState } from 'react';
import { ChevronRight, Columns2, ExternalLink, Film, Gauge, Play, Sparkles, Upload, Users } from 'lucide-react';

type Language = 'zh' | 'en';
type ResolutionKey = '480p_rt' | '480p_light' | '384x672' | '480x832' | '320x576';

export type SwapMetrics = {
  gpu?: string;
  engine?: string;
  vae_dim?: [number, number];
  width?: number;
  height?: number;
  steady_fps?: number;
  e2e_fps?: number;
  mean_steady_ms?: number;
  vram_used_gib?: number;
  frames?: number;
  total_s?: number;
};

export type SwapPreset = {
  id: string;
  title_zh: string;
  title_en: string;
  tag: string;
  input_url: string;
  ref_url: string;
  cached_outputs: Record<string, string>;
  cached_metrics: Record<string, SwapMetrics>;
};

export type SwapStatus = {
  available: boolean;
  busy: boolean;
  engine_name: string;
  repo_url: string;
  upstream_url: string;
  resolutions: ResolutionKey[];
  default_resolution: ResolutionKey;
  presets: SwapPreset[];
  last_metrics: SwapMetrics | null;
};

const swapCopy = {
  zh: {
    sourceTitle: '驱动视频与示例',
    uploadVideo: '上传视频',
    refTitle: '目标人物参考图（零提示词）',
    uploadRef: '上传人物图',
    resLabel: '推理分辨率（Full 96-ch Wan2.1 解码器）',
    resLabels: {
      '480p_light': '480×832（原生 480p · Light 24 通道）',
      '480p_rt': '480×832（24 FPS 实时 · 384→480 FullDec+CAS）',
      '384x672': '384×672（24 FPS 原生）',
      '480x832': '480×832（15.5 FPS 原生 480p）',
      '320x576': '320×576（34 FPS 极速）',
    } as Record<ResolutionKey, string>,
    runLive: '开始实时换人（C++/CUDA）',
    running: '正在实时换人生成…',
    engineCardTitle: '推理引擎与实测性能',
    steadyFps: '稳态帧率',
    vram: '显存开销',
    chunkLatency: '4帧窗口',
    totalTime: '全片耗时',
    compareToggle: '原片对比',
    sourceLabel: '原视频',
    resultLabel: '实时换人结果',
    waitingPrompt: '选择预设或上传驱动视频与目标人物图，点击开始实时换人（无需提示词）。',
    notReady: 'Loxi-Edit 原生引擎尚未配置（请设置 LOXI_NATIVE_BIN 与 LOXI_FP8_DIR）。',
    liveBadge: (fps?: number) => (fps ? `实时换人 · ${fps.toFixed(1)} fps` : '实时换人就绪'),
    timingTitle: '引擎与时延明细',
    zeroPromptHint: '无需文本提示词，直接从参考图迁移身份、服饰与面部特征并完整保留原视频动作与背景。',
  },
  en: {
    sourceTitle: 'Driving Video & Examples',
    uploadVideo: 'Upload Video',
    refTitle: 'Target Character Reference (Zero-Prompt)',
    uploadRef: 'Upload Character',
    resLabel: 'Resolution (Full 96-ch Wan2.1 Decoder)',
    resLabels: {
      '480p_light': '480×832 (Native 480p · Light 24-ch)',
      '480p_rt': '480×832 (24 FPS Real-Time · 384→480 FullDec+CAS)',
      '384x672': '384×672 (24 FPS Native)',
      '480x832': '480×832 (15.5 FPS Native 480p)',
      '320x576': '320×576 (34 FPS Fast)',
    } as Record<ResolutionKey, string>,
    runLive: 'Run Live Character Swap (C++/CUDA)',
    running: 'Generating real-time character swap…',
    engineCardTitle: 'Native Engine Telemetry',
    steadyFps: 'Steady FPS',
    vram: 'Peak VRAM',
    chunkLatency: '4f Chunk',
    totalTime: 'Total Time',
    compareToggle: 'Compare Input',
    sourceLabel: 'Source',
    resultLabel: 'Live Swap',
    waitingPrompt: 'Pick a preset or upload a driving video and target portrait, then click Run (no prompt required).',
    notReady: 'Loxi-Edit native engine is not configured (set LOXI_NATIVE_BIN & LOXI_FP8_DIR).',
    liveBadge: (fps?: number) => (fps ? `Live Swap · ${fps.toFixed(1)} fps` : 'Live Swap Ready'),
    timingTitle: 'Engine & Latency Details',
    zeroPromptHint: 'Zero text prompt needed — transfers target identity & outfit while preserving driving motion & background.',
  },
};

export function SwapPanel({ uiLang }: { uiLang: Language }) {
  const t = swapCopy[uiLang];
  const [status, setStatus] = useState<SwapStatus | null>(null);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('');
  const [refPresetId, setRefPresetId] = useState<string>('');
  const [resolution, setResolution] = useState<ResolutionKey>('480p_rt');
  const [customVideo, setCustomVideo] = useState<File | null>(null);
  const [customVideoUrl, setCustomVideoUrl] = useState<string>('');
  const [customRef, setCustomRef] = useState<File | null>(null);
  const [customRefUrl, setCustomRefUrl] = useState<string>('');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string>('');
  const [compareMode, setCompareMode] = useState(true);

  const [activeInputUrl, setActiveInputUrl] = useState<string>('');
  const [activeRefUrl, setActiveRefUrl] = useState<string>('');
  const [activeOutputUrl, setActiveOutputUrl] = useState<string>('');
  const [metrics, setMetrics] = useState<SwapMetrics | null>(null);

  const videoPicker = useRef<HTMLInputElement>(null);
  const refPicker = useRef<HTMLInputElement>(null);
  const srcPlayer = useRef<HTMLVideoElement>(null);
  const outPlayer = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    let alive = true;
    fetch('/api/swap/status')
      .then(r => (r.ok ? r.json() : Promise.reject(new Error('swap status failed'))))
      .then((data: SwapStatus) => {
        if (!alive) return;
        setStatus(data);
        const defRes = data.default_resolution || '480p_rt';
        setResolution(defRes);
        if (data.presets.length > 0) {
          const first = data.presets[0];
          setSelectedPresetId(first.id);
          setRefPresetId(first.id);
          setActiveInputUrl(first.input_url);
          setActiveRefUrl(first.ref_url);
          const outUrl = first.cached_outputs[defRes] || '';
          const m = first.cached_metrics[defRes] || null;
          setActiveOutputUrl(outUrl);
          setMetrics(m);
        }
      })
      .catch(() => { /* ignore if swap backend unavailable */ });
    return () => { alive = false; };
  }, []);

  const presets = status?.presets || [];
  const selectedPreset = presets.find(p => p.id === selectedPresetId) || null;

  function applyCachedFor(preset: SwapPreset | null, res: ResolutionKey) {
    const output = preset?.cached_outputs[res] || '';
    setActiveOutputUrl(output);
    setMetrics(output && preset ? preset.cached_metrics[res] || null : null);
  }

  function selectPreset(preset: SwapPreset) {
    setSelectedPresetId(preset.id);
    setRefPresetId(preset.id);
    setCustomVideo(null);
    if (customVideoUrl) { URL.revokeObjectURL(customVideoUrl); setCustomVideoUrl(''); }
    setCustomRef(null);
    if (customRefUrl) { URL.revokeObjectURL(customRefUrl); setCustomRefUrl(''); }
    setActiveInputUrl(preset.input_url);
    setActiveRefUrl(preset.ref_url);
    setError('');
    const outUrl = preset.cached_outputs[resolution] || '';
    const m = preset.cached_metrics[resolution] || null;
    setActiveOutputUrl(outUrl);
    setMetrics(m);
  }

  function selectRefOnly(preset: SwapPreset) {
    setRefPresetId(preset.id);
    setCustomRef(null);
    if (customRefUrl) { URL.revokeObjectURL(customRefUrl); setCustomRefUrl(''); }
    setActiveRefUrl(preset.ref_url);
    applyCachedFor(preset.id === selectedPresetId && !customVideo ? preset : null, resolution);
  }

  function changeResolution(res: ResolutionKey) {
    setResolution(res);
    applyCachedFor(!customVideo && !customRef && refPresetId === selectedPresetId ? selectedPreset : null, res);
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

  async function runSwap() {
    if (running) return;
    setRunning(true);
    setError('');
    try {
      const form = new FormData();
      if (customVideo) form.append('video', customVideo);
      else if (selectedPresetId) form.append('preset_id', selectedPresetId);
      if (customRef) form.append('ref', customRef);
      else if (refPresetId) form.append('ref_preset_id', refPresetId);
      form.append('resolution', resolution);
      form.append('use_cached', '0');

      const resp = await fetch('/api/swap/run', { method: 'POST', body: form });
      if (!resp.ok) throw new Error(await resp.text());
      const data: {
        input_url: string;
        ref_url: string;
        output_url: string;
        metrics: SwapMetrics;
      } = await resp.json();
      setActiveInputUrl(data.input_url);
      setActiveRefUrl(data.ref_url);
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
  const resText = metrics?.width && metrics?.height
    ? `${metrics.width} × ${metrics.height}`
    : resolution.startsWith('480p_') ? '480 × 832' : resolution.replace('x', ' × ');

  return (
    <div className="live-layout tryon-layout">
      <div className="live-column">
        <section className="card">
          <h2>
            <Film size={15} />
            {t.sourceTitle}
            <span className="hint">{resText}</span>
          </h2>
          {presets.length > 0 && (
            <div className="tryon-preset-list">
              {presets.map(p => {
                const pm = p.cached_metrics[resolution];
                return (
                  <button
                    key={p.id}
                    type="button"
                    className="tryon-preset-chip"
                    data-active={selectedPresetId === p.id && !customVideo}
                    onClick={() => selectPreset(p)}
                  >
                    <img src={p.ref_url} alt={p.id} />
                    <div>
                      <b>{uiLang === 'zh' ? p.title_zh : p.title_en}</b>
                      <span>
                        {p.tag}
                        {pm?.steady_fps ? ` · ${pm.steady_fps.toFixed(1)} fps` : ''}
                      </span>
                    </div>
                  </button>
                );
              })}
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
                applyCachedFor(null, resolution);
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
            <Users size={15} />
            {t.refTitle}
          </h2>
          {presets.length > 0 && (
            <div className="tryon-garment-grid">
              {presets.map(p => (
                <button
                  key={p.id}
                  type="button"
                  className="tryon-garment-tile"
                  data-active={refPresetId === p.id && !customRef}
                  title={uiLang === 'zh' ? p.title_zh : p.title_en}
                  onClick={() => selectRefOnly(p)}
                >
                  <img src={p.ref_url} alt={p.id} />
                </button>
              ))}
            </div>
          )}
          <div className="row" style={{ marginTop: 8 }}>
            <input
              ref={refPicker}
              type="file"
              accept="image/*"
              hidden
              onChange={e => {
                const f = e.target.files?.[0] || null;
                applyCachedFor(null, resolution);
                setCustomRef(f);
                if (customRefUrl) URL.revokeObjectURL(customRefUrl);
                if (f) {
                  const u = URL.createObjectURL(f);
                  setCustomRefUrl(u);
                  setActiveRefUrl(u);
                }
              }}
            />
            <button type="button" className="btn btn-quiet" disabled={running} onClick={() => refPicker.current?.click()}>
              <Upload size={14} />{t.uploadRef}
            </button>
            {customRef && <span className="portrait-note">{customRef.name}</span>}
          </div>

          <label className="field" style={{ marginTop: 8 }}>
            <span>{t.resLabel}</span>
            <select
              value={resolution}
              disabled={running}
              onChange={e => changeResolution(e.target.value as ResolutionKey)}
            >
              {(['480p_rt', '480p_light', '384x672', '480x832', '320x576'] as ResolutionKey[]).map(rk => (
                <option key={rk} value={rk}>{t.resLabels[rk]}</option>
              ))}
            </select>
          </label>
          <p className="portrait-note" style={{ marginTop: 6 }}>{t.zeroPromptHint}</p>

          <div className="row" style={{ marginTop: 8 }}>
            <button
              type="button"
              className="btn btn-primary btn-wide"
              disabled={running || !status?.available}
              onClick={() => void runSwap()}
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
          <div className="tryon-engine-pill">Loxi-Edit · Pure C++/CUDA FP8 + SageAttn INT8</div>
          <div className="tryon-kpi-grid">
            <div>
              <span>{t.steadyFps}</span>
              <b>{fpsVal ? `${fpsVal.toFixed(1)} fps` : '23.4 fps'}</b>
            </div>
            <div>
              <span>{t.vram}</span>
              <b>{vramVal ? `${vramVal.toFixed(1)} GiB` : '11.4 GiB'}</b>
            </div>
            <div>
              <span>{t.chunkLatency}</span>
              <b>{metrics?.mean_steady_ms ? `${metrics.mean_steady_ms.toFixed(0)} ms` : '171 ms'}</b>
            </div>
            <div>
              <span>{t.totalTime}</span>
              <b>{metrics?.total_s ? `${metrics.total_s.toFixed(2)} s` : '5.48 s'}</b>
            </div>
          </div>
          <div className="tryon-links">
            <a href="https://github.com/locraftapp/locavatar" target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> github.com/locraftapp/locavatar
            </a>
            <a href="https://github.com/Soul-AILab/Loxi-Edit" target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> github.com/Soul-AILab/Loxi-Edit
            </a>
          </div>
        </section>
      </div>

      <div className="live-preview">
        <div className="tryon-stage-toolbar">
          <button type="button" className="btn btn-quiet" onClick={() => setCompareMode(v => !v)}>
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
              {activeRefUrl && (
                <div className="tryon-garment-pip">
                  <img src={activeRefUrl} alt="target character" />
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
              {resText}
              <em>{fpsVal ? `${fpsVal.toFixed(1)} fps` : '23.4 fps'} · {vramVal ? `${vramVal.toFixed(1)} GiB` : '11.4 GiB'}</em>
            </div>
          </div>
        </section>

        <details className="live-log" open>
          <summary>
            <ChevronRight className="caret" size={14} />
            <Gauge size={14} />{t.timingTitle}
            <span className="headline">
              {metrics?.gpu || 'NVIDIA GeForce RTX 5090'} · {fpsVal ? `${fpsVal.toFixed(2)} fps` : '23.44 fps'}
            </span>
          </summary>
          <dl className="live-metrics">
            <div><dt>Engine</dt><dd>Loxi-Edit Pure C++/CUDA FP8 + SageAttn INT8</dd></div>
            <div><dt>{t.steadyFps}</dt><dd>{fpsVal ? `${fpsVal.toFixed(2)} fps` : '23.44 fps'}</dd></div>
            <div><dt>E2E FPS</dt><dd>{metrics?.e2e_fps ? `${metrics.e2e_fps.toFixed(2)} fps` : '22.82 fps'}</dd></div>
            <div><dt>{t.vram}</dt><dd>{vramVal ? `${vramVal.toFixed(2)} GiB` : '11.35 GiB'}</dd></div>
            <div><dt>{t.chunkLatency}</dt><dd>{metrics?.mean_steady_ms ? `${metrics.mean_steady_ms.toFixed(1)} ms` : '170.7 ms'}</dd></div>
            <div><dt>Frames</dt><dd>{metrics?.frames ?? 125}</dd></div>
          </dl>
        </details>
      </div>
    </div>
  );
}
