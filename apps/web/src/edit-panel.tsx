import { useEffect, useRef, useState } from 'react';
import { Columns2, ExternalLink, Film, Gauge, Play, Sparkles, Upload, Wand2 } from 'lucide-react';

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
    modelTitle: '实时编辑模型切换',
    sourceTitle: '源视频与官方示例',
    uploadVideo: '上传源视频',
    promptTitle: '编辑指令（Prompt）',
    promptPlaceholder: '输入视频编辑描述，例如：Turn the video into a watercolor wash style.',
    refTitle: '参考图（可选 · 支持换装/换人/换背景）',
    uploadRef1: '上传参考图 1',
    uploadRef2: '上传参考图 2',
    clearRefs: '清空参考图',
    resLabel: '输出分辨率档位',
    durLabel: '生成时长（秒）',
    runBtn: '开始实时编辑',
    running: '正在实时推理生成…',
    compareToggle: '原片对比',
    officialToggle: '显示官方结果',
    sourceLabel: '源视频',
    officialLabel: '官方结果',
    resultLabel: '实测生成结果',
    steadyFps: '稳态帧率',
    ttff: '首帧时延',
    vram: '峰值显存',
    inferTime: '推理耗时',
    reportLink: '查看双模型对比报告 HTML',
    waitingPrompt: '选择官方示例或上传视频与编辑提示词，切换 Vidu-S3 Editing-Mini / JoyAI-Video-Edit 1.1 运行实时编辑。',
  },
  en: {
    modelTitle: 'Live Video Editing Model',
    sourceTitle: 'Source Video & Official Presets',
    uploadVideo: 'Upload Video',
    promptTitle: 'Edit Instruction (Prompt)',
    promptPlaceholder: 'Describe the edit, e.g., Turn the video into a watercolor wash style.',
    refTitle: 'Reference Images (Optional · Subject / Outfit / Scene)',
    uploadRef1: 'Upload Ref 1',
    uploadRef2: 'Upload Ref 2',
    clearRefs: 'Clear Refs',
    resLabel: 'Resolution Preset',
    durLabel: 'Clip Duration (s)',
    runBtn: 'Run Live Video Edit',
    running: 'Generating edited video…',
    compareToggle: 'Compare Input',
    officialToggle: 'Show Official',
    sourceLabel: 'Source Video',
    officialLabel: 'Official Output',
    resultLabel: 'Edited Output',
    steadyFps: 'Steady FPS',
    ttff: 'TTFF',
    vram: 'Peak VRAM',
    inferTime: 'Infer Time',
    reportLink: 'Open Dual-Model HTML Comparison',
    waitingPrompt: 'Pick an official preset or upload a video + prompt, and switch between Vidu-S3 Editing-Mini and JoyAI-Video-Edit 1.1.',
  },
};

export function EditPanel({ uiLang }: { uiLang: Language }) {
  const t = copy[uiLang];
  const [status, setStatus] = useState<EditStatus | null>(null);
  const [modelId, setModelId] = useState<EditModelId>('vidu_s3_editing');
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
        const defModel = data.default_model || 'vidu_s3_editing';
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
      setActiveOutputUrl(data.output_url);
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

  return (
    <div className="live-layout">
      <div className="live-column">
        <section className="card">
          <h2><Wand2 size={15} />{t.modelTitle}</h2>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            {(status?.models || []).map(m => (
              <button
                key={m.id}
                type="button"
                onClick={() => switchModel(m.id)}
                style={{
                  textAlign: 'left',
                  padding: '10px 12px',
                  borderRadius: 10,
                  border: modelId === m.id ? '1.5px solid #38bdf8' : '1px solid rgba(148,163,184,0.22)',
                  background: modelId === m.id ? 'rgba(56,189,248,0.14)' : 'rgba(15,23,42,0.55)',
                  color: '#f8fafc',
                  cursor: 'pointer',
                }}
              >
                <div style={{ fontWeight: 700, fontSize: 13 }}>
                  {uiLang === 'zh' ? m.name_zh : m.name_en}
                </div>
                <div style={{ fontSize: 11, opacity: 0.72, marginTop: 3 }}>{m.params}</div>
                <div style={{ fontSize: 11, marginTop: 4, color: m.available ? '#4ade80' : '#f87171' }}>
                  {m.available ? (uiLang === 'zh' ? '● 已就绪' : '● Ready') : (uiLang === 'zh' ? '○ 权重加载中' : '○ Weights Pending')}
                </div>
              </button>
            ))}
          </div>
          {status?.compare_report_url && (
            <a
              href={status.compare_report_url}
              target="_blank"
              rel="noreferrer"
              style={{
                display: 'inline-flex', alignItems: 'center', gap: 6, marginTop: 10,
                fontSize: 12, color: '#38bdf8', textDecoration: 'none',
              }}
            >
              <ExternalLink size={13} />{t.reportLink}
            </a>
          )}
        </section>

        <section className="card">
          <h2>
            <Film size={15} />{t.sourceTitle}
            <button type="button" className="mini-btn" style={{ marginLeft: 'auto' }} onClick={() => videoPicker.current?.click()}>
              <Upload size={12} />{t.uploadVideo}
            </button>
            <input
              ref={videoPicker}
              type="file"
              accept="video/*"
              hidden
              onChange={e => {
                const f = e.target.files?.[0];
                if (!f) return;
                if (customVideoUrl) URL.revokeObjectURL(customVideoUrl);
                const u = URL.createObjectURL(f);
                setCustomVideo(f);
                setCustomVideoUrl(u);
                setActiveInputUrl(u);
                setActiveOfficialUrl('');
                setActiveOutputUrl('');
              }}
            />
          </h2>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 8 }}>
            {presets.map(p => (
              <button
                key={p.id}
                type="button"
                onClick={() => selectPreset(p)}
                style={{
                  textAlign: 'left',
                  padding: '8px 10px',
                  borderRadius: 8,
                  border: selectedPresetId === p.id && !customVideo ? '1.5px solid #38bdf8' : '1px solid rgba(148,163,184,0.2)',
                  background: selectedPresetId === p.id && !customVideo ? 'rgba(56,189,248,0.12)' : 'rgba(15,23,42,0.45)',
                  color: '#f1f5f9',
                  cursor: 'pointer',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 600 }}>{uiLang === 'zh' ? p.title_zh : p.title_en}</div>
                <div style={{ fontSize: 10, opacity: 0.65, marginTop: 2 }}>
                  {p.source_project}{p.ref_urls.length > 0 ? ` · ${p.ref_urls.length} ref` : ''}
                </div>
              </button>
            ))}
          </div>
        </section>

        <section className="card">
          <h2><Sparkles size={15} />{t.promptTitle}</h2>
          <textarea
            value={prompt}
            onChange={e => setPrompt(e.target.value)}
            rows={4}
            placeholder={t.promptPlaceholder}
            style={{
              width: '100%', borderRadius: 8, padding: 10, fontSize: 12.5,
              background: 'rgba(15,23,42,0.7)', color: '#f8fafc',
              border: '1px solid rgba(148,163,184,0.25)', resize: 'vertical',
            }}
          />

          <div style={{ marginTop: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <span style={{ fontSize: 12, opacity: 0.8 }}>{t.refTitle}</span>
              <button type="button" className="mini-btn" onClick={() => ref1Picker.current?.click()}>{t.uploadRef1}</button>
              {modelId === 'vidu_s3_editing' && (
                <button type="button" className="mini-btn" onClick={() => ref2Picker.current?.click()}>{t.uploadRef2}</button>
              )}
              {(displayedRef1 || displayedRef2) && (
                <button
                  type="button"
                  className="mini-btn"
                  onClick={() => {
                    setUsePresetRefs(false);
                    setCustomRef1(null); setCustomRef1Url('');
                    setCustomRef2(null); setCustomRef2Url('');
                  }}
                >
                  {t.clearRefs}
                </button>
              )}
              <input ref={ref1Picker} type="file" accept="image/*" hidden onChange={e => {
                const f = e.target.files?.[0];
                if (!f) return;
                setCustomRef1(f);
                setCustomRef1Url(URL.createObjectURL(f));
              }} />
              <input ref={ref2Picker} type="file" accept="image/*" hidden onChange={e => {
                const f = e.target.files?.[0];
                if (!f) return;
                setCustomRef2(f);
                setCustomRef2Url(URL.createObjectURL(f));
              }} />
            </div>
            {(displayedRef1 || displayedRef2) && (
              <div style={{ display: 'flex', gap: 8 }}>
                {displayedRef1 && <img src={displayedRef1} alt="ref1" style={{ height: 64, borderRadius: 6, border: '1px solid rgba(255,255,255,0.18)' }} />}
                {displayedRef2 && modelId === 'vidu_s3_editing' && (
                  <img src={displayedRef2} alt="ref2" style={{ height: 64, borderRadius: 6, border: '1px solid rgba(255,255,255,0.18)' }} />
                )}
              </div>
            )}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 8, marginTop: 12 }}>
            <div>
              <label style={{ fontSize: 11, opacity: 0.75, display: 'block', marginBottom: 4 }}>{t.resLabel}</label>
              <select
                value={resolution}
                onChange={e => setResolution(e.target.value)}
                style={{ width: '100%', padding: '7px 10px', borderRadius: 8, background: 'rgba(15,23,42,0.8)', color: '#f8fafc', border: '1px solid rgba(148,163,184,0.25)' }}
              >
                {(status?.resolutions || []).map(r => (
                  <option key={r.id} value={r.id}>{uiLang === 'zh' ? r.label_zh : r.label_en}</option>
                ))}
              </select>
            </div>
            <div>
              <label style={{ fontSize: 11, opacity: 0.75, display: 'block', marginBottom: 4 }}>{t.durLabel}</label>
              <input
                type="number"
                min={1}
                max={10}
                step={0.5}
                value={duration}
                onChange={e => setDuration(Number(e.target.value) || 3)}
                style={{ width: '100%', padding: '7px 10px', borderRadius: 8, background: 'rgba(15,23,42,0.8)', color: '#f8fafc', border: '1px solid rgba(148,163,184,0.25)' }}
              />
            </div>
          </div>

          <button
            type="button"
            className="primary-btn"
            disabled={running || !activeModelInfo?.available || !prompt.trim()}
            onClick={runEdit}
            style={{ width: '100%', marginTop: 12 }}
          >
            <Play size={14} />{running ? t.running : `${t.runBtn} · ${modelId === 'vidu_s3_editing' ? 'Vidu-S3' : 'JoyAI 1.1'}`}
          </button>
          {error && <div style={{ marginTop: 8, fontSize: 12, color: '#f87171', whiteSpace: 'pre-wrap' }}>{error}</div>}
        </section>
      </div>

      <div className="live-stage">
        <div className="stage-head">
          <div className="stage-title">
            <Gauge size={15} />
            <span>{activeModelInfo ? (uiLang === 'zh' ? activeModelInfo.name_zh : activeModelInfo.name_en) : 'Live Edit'}</span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="mini-btn" onClick={() => setCompareMode(v => !v)}>
              <Columns2 size={13} />{t.compareToggle}
            </button>
            {activeOfficialUrl && (
              <button type="button" className="mini-btn" onClick={() => setShowOfficial(v => !v)}>
                {t.officialToggle}
              </button>
            )}
            <button type="button" className="mini-btn" onClick={syncPlay}>
              <Play size={13} />Sync
            </button>
          </div>
        </div>

        <div style={{
          display: 'grid',
          gridTemplateColumns: `repeat(${1 + (compareMode && activeInputUrl ? 1 : 0) + (showOfficial && activeOfficialUrl ? 1 : 0)}, minmax(0, 1fr))`,
          gap: 12,
          padding: 12,
        }}>
          {compareMode && activeInputUrl && (
            <div style={{ background: '#020617', borderRadius: 10, overflow: 'hidden', border: '1px solid rgba(148,163,184,0.2)' }}>
              <div style={{ padding: '6px 10px', fontSize: 11, opacity: 0.75 }}>{t.sourceLabel}</div>
              <video ref={srcPlayer} src={activeInputUrl} controls loop muted playsInline style={{ width: '100%', display: 'block', maxHeight: 420, objectFit: 'contain' }} />
            </div>
          )}
          {showOfficial && activeOfficialUrl && (
            <div style={{ background: '#020617', borderRadius: 10, overflow: 'hidden', border: '1px solid rgba(148,163,184,0.2)' }}>
              <div style={{ padding: '6px 10px', fontSize: 11, color: '#fbbf24' }}>{t.officialLabel}</div>
              <video ref={offPlayer} src={activeOfficialUrl} controls loop muted playsInline style={{ width: '100%', display: 'block', maxHeight: 420, objectFit: 'contain' }} />
            </div>
          )}
          <div style={{ background: '#020617', borderRadius: 10, overflow: 'hidden', border: '1.5px solid rgba(56,189,248,0.45)' }}>
            <div style={{ padding: '6px 10px', fontSize: 11, color: '#38bdf8' }}>
              {t.resultLabel} · {modelId === 'vidu_s3_editing' ? 'Vidu-S3 Editing-Mini' : 'JoyAI-Video-Edit 1.1'}
            </div>
            {activeOutputUrl ? (
              <video ref={outPlayer} src={activeOutputUrl} controls loop muted playsInline style={{ width: '100%', display: 'block', maxHeight: 420, objectFit: 'contain' }} />
            ) : (
              <div style={{ padding: 36, textAlign: 'center', fontSize: 13, opacity: 0.65 }}>{t.waitingPrompt}</div>
            )}
          </div>
        </div>

        {metrics && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 10, padding: '0 12px 14px' }}>
            <div className="metric-box">
              <div className="metric-label">{t.steadyFps}</div>
              <div className="metric-val">{metrics.steady_fps ? `${metrics.steady_fps.toFixed(2)} fps` : '—'}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">{t.ttff}</div>
              <div className="metric-val">{metrics.ttff_s ? `${metrics.ttff_s.toFixed(2)} s` : '—'}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">{t.vram}</div>
              <div className="metric-val">{metrics.peak_vram_gib ? `${metrics.peak_vram_gib.toFixed(2)} GiB` : '—'}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">{t.inferTime}</div>
              <div className="metric-val">{metrics.infer_total_s ? `${metrics.infer_total_s.toFixed(2)} s` : '—'}</div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
