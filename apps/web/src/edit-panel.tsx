import { useEffect, useRef, useState } from 'react';
import {
  ChevronRight,
  Columns2,
  ExternalLink,
  Film,
  Gauge,
  ImagePlus,
  Play,
  Sparkles,
  Upload,
  Wand2,
} from 'lucide-react';

type Language = 'zh' | 'en';
type EditModelId = 'vidu_s3_editing' | 'joyai_edit_1_1';

export type EditMetrics = {
  engine?: string;
  gpu?: string;
  quantization?: string;
  output_size?: [number, number];
  frames?: number;
  steady_fps?: number;
  e2e_infer_fps?: number;
  ttff_s?: number;
  infer_total_s?: number;
  wall_total_s?: number;
  peak_vram_gib?: number;
};

export type EditModelInfo = {
  id: EditModelId;
  name_zh: string;
  name_en: string;
  available: boolean;
  params: string;
  supports_refs: number;
  upstream_url: string;
};

export type EditPreset = {
  id: string;
  source_project: string;
  title_zh: string;
  title_en: string;
  prompt: string;
  prompt_vidu: string;
  thumb_url?: string;
  input_url: string;
  official_output_url: string;
  ref_urls: string[];
  cached_outputs: Record<string, string>;
  cached_metrics: Record<string, EditMetrics>;
};

export type EditStatus = {
  available: boolean;
  busy: boolean;
  active_model: EditModelId;
  default_model: EditModelId;
  models: EditModelInfo[];
  resolutions: { id: string; label_zh: string; label_en: string }[];
  default_resolution: string;
  compare_report_url: string;
  presets: EditPreset[];
  last_metrics: EditMetrics | null;
};

const copy = {
  zh: {
    sourceTitle: '源视频与官方示例',
    uploadVideo: '上传源视频',
    modelTitle: '编辑模型与指令',
    promptLabel: '编辑指令（Prompt）',
    promptPlaceholder: '输入视频编辑描述，例如：Turn the video into a watercolor wash style.',
    refLabel: '参考图（可选 · 换人/换装/换背景）',
    uploadRef1: '参考图 1',
    uploadRef2: '参考图 2',
    clearRefs: '清空',
    resLabel: '输出分辨率档位',
    durLabel: '生成时长',
    runLive: '运行实时编辑',
    running: '正在实时编辑推理…',
    notReady: '实时编辑引擎或权重尚未就绪。',
    engineCardTitle: '实时编辑引擎性能',
    steadyFps: '稳态帧率',
    ttff: '首帧时延',
    vram: '峰值显存',
    inferTime: '推理耗时',
    compareToggle: '原片对比',
    officialToggle: '官方结果',
    syncReplay: '同步重播',
    sourceLabel: '源视频',
    officialLabel: '官方成品',
    liveBadge: (model: EditModelId, fps?: number) => {
      const tag = model === 'vidu_s3_editing' ? 'Vidu-S3 Editing-Mini' : 'JoyAI-Video-Edit 1.1';
      return fps ? `${tag} · ${fps.toFixed(1)} fps` : tag;
    },
    waitingPrompt: '选择左侧官方示例或上传视频，点击“运行实时编辑”即可预览实时编辑效果。',
    timingTitle: '实时编辑引擎详细指标',
    reportLink: '查看双模型 HTML 对照报告',
  },
  en: {
    sourceTitle: 'Source Video & Official Presets',
    uploadVideo: 'Upload Video',
    modelTitle: 'Edit Engine & Instruction',
    promptLabel: 'Edit Prompt',
    promptPlaceholder: 'Describe the edit, e.g., Turn the video into a watercolor wash style.',
    refLabel: 'Reference Images (Optional · Subject / Outfit / Scene)',
    uploadRef1: 'Ref Image 1',
    uploadRef2: 'Ref Image 2',
    clearRefs: 'Clear',
    resLabel: 'Output Resolution',
    durLabel: 'Clip Duration',
    runLive: 'Run Live Video Edit',
    running: 'Running live edit…',
    notReady: 'Live edit engine or weights are not ready yet.',
    engineCardTitle: 'Live Edit Engine Telemetry',
    steadyFps: 'Steady FPS',
    ttff: 'TTFF',
    vram: 'Peak VRAM',
    inferTime: 'Infer Time',
    compareToggle: 'Compare Input',
    officialToggle: 'Official Result',
    syncReplay: 'Sync Replay',
    sourceLabel: 'Source Video',
    officialLabel: 'Official Output',
    liveBadge: (model: EditModelId, fps?: number) => {
      const tag = model === 'vidu_s3_editing' ? 'Vidu-S3 Editing-Mini' : 'JoyAI-Video-Edit 1.1';
      return fps ? `${tag} · ${fps.toFixed(1)} fps` : tag;
    },
    waitingPrompt: 'Pick a preset or upload a source video and click Run Live Video Edit.',
    timingTitle: 'Live Edit Detailed Telemetry',
    reportLink: 'Open Dual-Model HTML Comparison Report',
  },
};

export function EditPanel({ uiLang }: { uiLang: Language }) {
  const t = copy[uiLang];
  const [status, setStatus] = useState<EditStatus | null>(null);
  const [modelId, setModelId] = useState<EditModelId>('joyai_edit_1_1');
  const [selectedPresetId, setSelectedPresetId] = useState<string>('');
  const [resolution, setResolution] = useState<string>('480p');
  const [duration, setDuration] = useState<number>(4);
  const [prompt, setPrompt] = useState<string>('');
  const [customVideo, setCustomVideo] = useState<File | null>(null);
  const [customVideoUrl, setCustomVideoUrl] = useState<string>('');
  const [customRef1, setCustomRef1] = useState<File | null>(null);
  const [customRef1Url, setCustomRef1Url] = useState<string>('');
  const [customRef2, setCustomRef2] = useState<File | null>(null);
  const [customRef2Url, setCustomRef2Url] = useState<string>('');
  const [usePresetRefs, setUsePresetRefs] = useState<boolean>(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string>('');
  const [compareMode, setCompareMode] = useState(true);
  const [showOfficial, setShowOfficial] = useState(true);

  const [activeInputUrl, setActiveInputUrl] = useState<string>('');
  const [activeOfficialUrl, setActiveOfficialUrl] = useState<string>('');
  const [activeOutputUrl, setActiveOutputUrl] = useState<string>('');
  const [metrics, setMetrics] = useState<EditMetrics | null>(null);

  const videoPicker = useRef<HTMLInputElement>(null);
  const ref1Picker = useRef<HTMLInputElement>(null);
  const ref2Picker = useRef<HTMLInputElement>(null);
  const srcPlayer = useRef<HTMLVideoElement>(null);
  const offPlayer = useRef<HTMLVideoElement>(null);
  const outPlayer = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    let alive = true;
    fetch('/api/edit/status')
      .then(r => (r.ok ? r.json() : Promise.reject(new Error('edit status failed'))))
      .then((data: EditStatus) => {
        if (!alive) return;
        setStatus(data);
        const joyReady = data.models.find(m => m.id === 'joyai_edit_1_1')?.available;
        const defModel: EditModelId = joyReady ? 'joyai_edit_1_1' : (data.default_model || 'vidu_s3_editing');
        setModelId(defModel);
        setResolution(data.default_resolution || '480p');
        if (data.presets.length > 0) {
          const first = data.presets[0];
          setSelectedPresetId(first.id);
          setActiveInputUrl(first.input_url);
          setActiveOfficialUrl(first.official_output_url || '');
          setPrompt(defModel === 'vidu_s3_editing' ? (first.prompt_vidu || first.prompt) : first.prompt);
          setActiveOutputUrl(first.cached_outputs[defModel] || '');
          setMetrics(first.cached_metrics[defModel] || null);
        }
      })
      .catch(() => {});
    return () => { alive = false; };
  }, []);

  const presets = status?.presets || [];
  const selectedPreset = presets.find(p => p.id === selectedPresetId) || null;
  const activeModelInfo = status?.models.find(m => m.id === modelId) || null;

  function switchModel(nextModel: EditModelId) {
    setModelId(nextModel);
    setError('');
    if (selectedPreset && !customVideo) {
      setPrompt(nextModel === 'vidu_s3_editing' ? (selectedPreset.prompt_vidu || selectedPreset.prompt) : selectedPreset.prompt);
      setActiveOutputUrl(selectedPreset.cached_outputs[nextModel] || '');
      setMetrics(selectedPreset.cached_metrics[nextModel] || null);
    }
  }

  function selectPreset(preset: EditPreset) {
    setSelectedPresetId(preset.id);
    setCustomVideo(null);
    if (customVideoUrl) { URL.revokeObjectURL(customVideoUrl); setCustomVideoUrl(''); }
    setCustomRef1(null);
    if (customRef1Url) { URL.revokeObjectURL(customRef1Url); setCustomRef1Url(''); }
    setCustomRef2(null);
    if (customRef2Url) { URL.revokeObjectURL(customRef2Url); setCustomRef2Url(''); }
    setUsePresetRefs(true);
    setActiveInputUrl(preset.input_url);
    setActiveOfficialUrl(preset.official_output_url || '');
    setPrompt(modelId === 'vidu_s3_editing' ? (preset.prompt_vidu || preset.prompt) : preset.prompt);
    setActiveOutputUrl(preset.cached_outputs[modelId] || '');
    setMetrics(preset.cached_metrics[modelId] || null);
    setError('');
  }

  function syncPlay() {
    for (const ref of [srcPlayer, offPlayer, outPlayer]) {
      if (ref.current) {
        ref.current.currentTime = 0;
        void ref.current.play().catch(() => {});
      }
    }
  }

  async function runEdit() {
    if (running) return;
    setRunning(true);
    setError('');
    try {
      const form = new FormData();
      form.append('model', modelId);
      form.append('resolution', resolution);
      form.append('duration', String(duration));
      form.append('prompt', prompt);
      form.append('use_preset_refs', usePresetRefs ? '1' : '0');
      if (customVideo) form.append('video', customVideo);
      else if (selectedPresetId) form.append('preset_id', selectedPresetId);
      if (customRef1) form.append('ref1', customRef1);
      if (customRef2) form.append('ref2', customRef2);

      const resp = await fetch('/api/edit/run', { method: 'POST', body: form });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json() as {
        input_url: string;
        output_url: string;
        metrics: EditMetrics;
      };
      setActiveInputUrl(data.input_url);
      setActiveOutputUrl(`${data.output_url}?t=${Date.now()}`);
      setMetrics(data.metrics || null);
      setTimeout(syncPlay, 150);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }

  const displayedRef1 = customRef1Url || (usePresetRefs && selectedPreset?.ref_urls?.[0]) || '';
  const displayedRef2 = customRef2Url || (usePresetRefs && selectedPreset?.ref_urls?.[1]) || '';
  const fpsVal = metrics?.steady_fps;
  const ttffVal = metrics?.ttff_s;
  const vramVal = metrics?.peak_vram_gib;
  const inferVal = metrics?.infer_total_s;
  const resText = metrics?.output_size
    ? `${metrics.output_size[0]} × ${metrics.output_size[1]}`
    : resolution;

  const visibleCols =
    (compareMode && activeInputUrl ? 1 : 0) +
    (showOfficial && activeOfficialUrl ? 1 : 0) +
    1;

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
                const pm = p.cached_metrics[modelId];
                return (
                  <button
                    key={p.id}
                    type="button"
                    className="tryon-preset-chip edit-preset-chip"
                    data-active={selectedPresetId === p.id && !customVideo}
                    onClick={() => selectPreset(p)}
                  >
                    {p.thumb_url ? (
                      <img src={p.thumb_url} alt={p.id} className="edit-preset-thumb" />
                    ) : (
                      <div className="edit-preset-thumb" />
                    )}
                    <div>
                      <b>{uiLang === 'zh' ? p.title_zh : p.title_en}</b>
                      <span>
                        {p.source_project}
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
                setCustomVideo(f);
                setActiveOutputUrl('');
                setActiveOfficialUrl('');
                setMetrics(null);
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
            <Wand2 size={15} />
            {t.modelTitle}
          </h2>
          <div className="edit-model-grid">
            {(status?.models || []).map(m => (
              <button
                key={m.id}
                type="button"
                className="edit-model-chip"
                data-active={modelId === m.id}
                onClick={() => switchModel(m.id)}
              >
                <b>{m.id === 'vidu_s3_editing' ? 'Vidu-S3 Editing-Mini' : 'JoyAI-Video-Edit 1.1'}</b>
                <span>
                  {m.id === 'vidu_s3_editing'
                    ? (uiLang === 'zh' ? 'C++ INT4+INT8 · 双参考图' : 'C++ INT4+INT8 · 2 Refs')
                    : (uiLang === 'zh' ? 'FP8+INT4 4090 · MLLM全能' : 'FP8+INT4 4090 · MLLM')}
                </span>
              </button>
            ))}
          </div>

          <label className="field" style={{ marginTop: 8 }}>
            <span>{t.promptLabel}</span>
            <textarea
              className="tryon-prompt"
              rows={3}
              value={prompt}
              disabled={running}
              placeholder={t.promptPlaceholder}
              onChange={e => setPrompt(e.target.value)}
            />
          </label>

          <div className="field" style={{ marginTop: 8 }}>
            <span>{t.refLabel}</span>
            <div className="row">
              <input
                ref={ref1Picker}
                type="file"
                accept="image/*"
                hidden
                onChange={e => {
                  const f = e.target.files?.[0] || null;
                  setCustomRef1(f);
                  if (customRef1Url) URL.revokeObjectURL(customRef1Url);
                  setCustomRef1Url(f ? URL.createObjectURL(f) : '');
                }}
              />
              <input
                ref={ref2Picker}
                type="file"
                accept="image/*"
                hidden
                onChange={e => {
                  const f = e.target.files?.[0] || null;
                  setCustomRef2(f);
                  if (customRef2Url) URL.revokeObjectURL(customRef2Url);
                  setCustomRef2Url(f ? URL.createObjectURL(f) : '');
                }}
              />
              <button type="button" className="btn btn-quiet" disabled={running} onClick={() => ref1Picker.current?.click()}>
                <ImagePlus size={14} />{t.uploadRef1}
              </button>
              {modelId === 'vidu_s3_editing' && (
                <button type="button" className="btn btn-quiet" disabled={running} onClick={() => ref2Picker.current?.click()}>
                  <ImagePlus size={14} />{t.uploadRef2}
                </button>
              )}
              {(displayedRef1 || displayedRef2) && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={running}
                  onClick={() => {
                    setCustomRef1(null); setCustomRef1Url('');
                    setCustomRef2(null); setCustomRef2Url('');
                    setUsePresetRefs(false);
                  }}
                >
                  {t.clearRefs}
                </button>
              )}
            </div>
            {(displayedRef1 || displayedRef2) && (
              <div className="edit-ref-row">
                {displayedRef1 && <div className="edit-ref-thumb"><img src={displayedRef1} alt="ref1" /></div>}
                {displayedRef2 && modelId === 'vidu_s3_editing' && (
                  <div className="edit-ref-thumb"><img src={displayedRef2} alt="ref2" /></div>
                )}
              </div>
            )}
          </div>

          <div className="edit-model-grid" style={{ marginTop: 8 }}>
            <label className="field">
              <span>{t.resLabel}</span>
              <select value={resolution} disabled={running} onChange={e => setResolution(e.target.value)}>
                {(status?.resolutions || [
                  { id: '480p', label_zh: '480p 均衡实时', label_en: '480p Balanced' },
                  { id: '384p', label_zh: '384p 极速实时', label_en: '384p Ultra-Fast' },
                  { id: '512p', label_zh: '512p 高清细节', label_en: '512p High-Detail' },
                ]).map(r => (
                  <option key={r.id} value={r.id}>{uiLang === 'zh' ? r.label_zh : r.label_en}</option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>{t.durLabel}</span>
              <select value={duration} disabled={running} onChange={e => setDuration(Number(e.target.value))}>
                {[2, 3, 4, 6, 8].map(s => (
                  <option key={s} value={s}>{s} s</option>
                ))}
              </select>
            </label>
          </div>

          <div className="row" style={{ marginTop: 10 }}>
            <button
              type="button"
              className="btn btn-primary btn-wide"
              disabled={running || !activeModelInfo?.available || !prompt.trim()}
              onClick={() => void runEdit()}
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
          <div className="tryon-engine-pill">
            {modelId === 'vidu_s3_editing'
              ? 'Vidu-S3 Editing-Mini · C++/CUDA INT4+INT8'
              : 'JoyAI-Video-Edit 1.1 · FP8-Img + INT4-Txt'}
          </div>
          <div className="tryon-kpi-grid">
            <div>
              <span>{t.steadyFps}</span>
              <b>{fpsVal ? `${fpsVal.toFixed(2)} fps` : '—'}</b>
            </div>
            <div>
              <span>{t.ttff}</span>
              <b>{ttffVal ? `${ttffVal.toFixed(2)} s` : '—'}</b>
            </div>
            <div>
              <span>{t.vram}</span>
              <b>{vramVal ? `${vramVal.toFixed(2)} GiB` : '—'}</b>
            </div>
            <div>
              <span>{t.inferTime}</span>
              <b>{inferVal ? `${inferVal.toFixed(2)} s` : '—'}</b>
            </div>
          </div>
          <div className="tryon-links">
            <a href={status?.compare_report_url || '/benchmark/live_edit_compare/index.html'} target="_blank" rel="noreferrer">
              <ExternalLink size={12} /> {t.reportLink}
            </a>
            {activeModelInfo?.upstream_url && (
              <a href={activeModelInfo.upstream_url} target="_blank" rel="noreferrer">
                <ExternalLink size={12} /> {activeModelInfo.upstream_url.replace(/^https?:\/\//, '')}
              </a>
            )}
          </div>
        </section>
      </div>

      <div className="live-preview">
        <div className="tryon-stage-toolbar">
          <button type="button" className="btn btn-quiet" onClick={() => setCompareMode(v => !v)}>
            <Columns2 size={14} />{t.compareToggle}
          </button>
          {activeOfficialUrl && (
            <button type="button" className="btn btn-quiet" onClick={() => setShowOfficial(v => !v)}>
              <Columns2 size={14} />{t.officialToggle}
            </button>
          )}
          <button type="button" className="btn btn-quiet" onClick={syncPlay}>
            <Play size={14} />{t.syncReplay}
          </button>
          {selectedPreset && (
            <span className="tryon-stage-title">
              {uiLang === 'zh' ? selectedPreset.title_zh : selectedPreset.title_en}
            </span>
          )}
        </div>

        <section className={`edit-stage-grid cols-${visibleCols}`}>
          {compareMode && activeInputUrl && (
            <div className="edit-video-card">
              <video ref={srcPlayer} src={activeInputUrl} playsInline autoPlay loop muted controls />
              <div className="live-badge top">{t.sourceLabel}</div>
              {displayedRef1 && (
                <div className="tryon-garment-pip">
                  <img src={displayedRef1} alt="reference" />
                </div>
              )}
            </div>
          )}

          {showOfficial && activeOfficialUrl && (
            <div className="edit-video-card">
              <video ref={offPlayer} src={activeOfficialUrl} playsInline autoPlay loop muted controls />
              <div className="live-badge top">{t.officialLabel}</div>
            </div>
          )}

          <div className="edit-video-card main">
            {activeOutputUrl ? (
              <video ref={outPlayer} src={activeOutputUrl} playsInline autoPlay loop muted controls />
            ) : (
              <div className="tryon-placeholder">{t.waitingPrompt}</div>
            )}
            <div className="live-badge top">
              <span className={activeOutputUrl ? 'dot active' : 'dot'} />
              {t.liveBadge(modelId, fpsVal)}
            </div>
            <div className="live-badge bottom">
              {resText}
              <em>
                {fpsVal ? `${fpsVal.toFixed(1)} fps` : '—'} · {vramVal ? `${vramVal.toFixed(1)} GiB` : '—'}
              </em>
            </div>
          </div>
        </section>

        <details className="live-log" open>
          <summary>
            <ChevronRight className="caret" size={14} />
            <Gauge size={14} />{t.timingTitle}
            <span className="headline">
              {metrics?.gpu || 'NVIDIA GeForce RTX 4090'} · {fpsVal ? `${fpsVal.toFixed(2)} fps` : '—'}
            </span>
          </summary>
          <dl className="live-metrics">
            <div><dt>Engine</dt><dd>{metrics?.engine || activeModelInfo?.name_en || modelId}</dd></div>
            <div><dt>Quantization</dt><dd>{metrics?.quantization || activeModelInfo?.params || '—'}</dd></div>
            <div><dt>{t.steadyFps}</dt><dd>{fpsVal ? `${fpsVal.toFixed(2)} fps` : '—'}</dd></div>
            <div><dt>E2E FPS</dt><dd>{metrics?.e2e_infer_fps ? `${metrics.e2e_infer_fps.toFixed(2)} fps` : '—'}</dd></div>
            <div><dt>{t.ttff}</dt><dd>{ttffVal ? `${ttffVal.toFixed(2)} s` : '—'}</dd></div>
            <div><dt>{t.vram}</dt><dd>{vramVal ? `${vramVal.toFixed(2)} GiB` : '—'}</dd></div>
            <div><dt>Frames</dt><dd>{metrics?.frames ?? '—'}</dd></div>
          </dl>
        </details>
      </div>
    </div>
  );
}
