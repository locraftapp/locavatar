import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { AudioLines, Mic, MicOff, Square, Video } from 'lucide-react';
import { openProxyStream, type DialogueConfig } from './avatar-live-proxy';
import './styles/avatar-live.css';

const endpoint = '/api/avatar-live';

type Language = 'zh' | 'en';
type Status = {
  phase: string; error: string | null; languages: Language[]; busy: boolean;
  proxy_origins?: string[]; server_clock_ms?: number; configured_dialogue?: boolean;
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
const emptyDialogue: DialogueConfig = { endpoint: '', model: '', api_key: '' };

const stageLabels: Record<string, string> = {
  loading: '正在加载模型', generating_idle: '正在生成待机动作', generating_intro: '正在生成自我介绍',
  generating_quick_replies: '正在预生成常用回复',
  ready: '等待开始对话', connecting: '正在连接', intro: '洛洛正在介绍自己', idle: '等你开口',
  listening: '正在听', endpoint: '正在生成回复', reacting: '洛洛正在想', speaking: '洛洛正在说', error: '连接或生成失败',
  unrecognized: '没听清，请再说一次',
};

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
  const [dialogue, setDialogue] = useState<DialogueConfig>(emptyDialogue);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ text: string; failed: boolean } | null>(null);
  const [dialogueWarning, setDialogueWarning] = useState('');
  const hasDialogue = Object.values(dialogue).some(value => value.trim());
  const dialogueComplete = Boolean(dialogue.endpoint.trim() && dialogue.model.trim());

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const sentAt = performance.now();
        const response = await fetch(`${endpoint}/status`, { cache: 'no-store' });
        if (!response.ok) throw new Error('WebRTC 服务未启动');
        const current: Status = await response.json();
        if (active) {
          const receivedAt = performance.now();
          const rtt = receivedAt - sentAt;
          if (current.server_clock_ms !== undefined && (!clock.current || rtt < clock.current.rtt)) {
            clock.current = { offset: current.server_clock_ms - (sentAt + receivedAt) / 2, rtt };
          }
          setStatus(current);
          if (current.languages.length === 1) setLanguage(current.languages[0]);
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

  function updateDialogue(field: keyof DialogueConfig, value: string) {
    setDialogue(current => ({ ...current, [field]: value }));
    setTestResult(null);
  }

  async function testDialogue() {
    setTesting(true);
    setTestResult(null);
    try {
      const response = await fetch(`${endpoint}/llm/test`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(dialogue),
        signal: AbortSignal.timeout(25000),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || '接口测试失败');
      setTestResult({ failed: false, text: `测试成功 · ${seconds(result.milliseconds)} · ${result.reply}` });
    } catch (failure) {
      setTestResult({ failed: true, text: failure instanceof Error ? failure.message : '接口测试失败' });
    } finally {
      setTesting(false);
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
        setStageTimes({ speech: event.speech_ms });
      } else if (event.reusing_speculation) setEarly(true);
    }
    if (event.stage === 'speaking') {
      const replyMediaTime = connection.current?.proxy ? event.reply_media_time : undefined;
      setTiming(current => current && current.turn === event.turn
          ? { ...current, replyMediaTime, queuedMs: event.queued_ms,
          scheduledMs: event.scheduled_wait_ms }
        : current);
    }
    if (event.stage === 'llm_fallback' && event.message) setDialogueWarning(event.message);
    if (event.stage === 'error' && event.message) {
      setError(event.message);
      setTiming(null);
    }
    if (stageLabels[event.stage] && (event.stage !== 'speaking' || !connection.current?.proxy)) setStage(event.stage);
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
    const llm = hasDialogue ? dialogue : null;
    let audio: AudioContext | undefined;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('请使用 localhost 或 HTTPS 打开页面以启用麦克风');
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
          setError('WebRTC 连接已断开');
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
      setError(failure instanceof Error ? failure.message : String(failure));
    }
  }

  const visualStage = (stage === 'endpoint' || stage === 'reacting') && playout !== 'waiting' ? 'speaking' : stage;
  const label = stageLabels[visualStage || status?.phase || ''] || '等待本地 WebRTC 服务';
  const canConnect = status?.phase === 'ready' && !status.busy && !connecting && !connected && (!hasDialogue || dialogueComplete);
  const micLabel = !connected ? '尚未连接麦克风' : muted ? '麦克风已静音' : micReceiving ? '可以开口说话' : '正在等待麦克风音频';
  const replyLabel = stage === 'endpoint' || stage === 'reacting' ? '正在生成回复' : stage === 'listening' ? '等你说完' : stage === 'intro' ? '正在自我介绍' : '说一句开始对话';

  return <main className="live-shell">
    <header className="live-header"><strong>LocAvatar</strong><span className="header-divider" /><span>语音互动</span></header>
    <div className="live-layout">
      <section className="live-stage" aria-label="数字人画面">
        <video ref={player} poster={`${endpoint}/poster`} playsInline autoPlay onClick={() => void player.current?.play().catch(() => {})} />
        <div className="live-overlay"><span className={connected ? 'status-dot active' : 'status-dot'} />{label}</div>
        <div className="live-format"><Video size={15} /> 576 × 960 <span>24 fps</span></div>
      </section>
      <section className="live-panel">
        <div className="live-title"><AudioLines size={25} /><h1>和洛洛对话</h1></div>
        <p className="live-description">点击「开始对话」并授权麦克风。连上后洛洛会先自我介绍，然后可以问她「你是谁」或「现在几点」。</p>
        <div className="live-control">
          <label htmlFor="live-language">对话语言</label>
          <select id="live-language" value={language} disabled={connected || connecting} onChange={(event) => setLanguage(event.target.value as Language)}>
            {(status?.languages || ['zh', 'en']).map(option => <option value={option} key={option}>{option === 'zh' ? '普通话' : 'English'}</option>)}
          </select>
        </div>
        <details className="live-llm">
          <summary>实时 LLM 接口 <span>{hasDialogue ? '自定义' : status?.configured_dialogue ? '服务端 .env' : '内置回复'}</span></summary>
          <p>支持兼容 Chat Completions 的接口。留空时使用服务端 .env 中的配置，两者都没有时使用内置回复，由 Piper 朗读。</p>
          <p>启用后，识别文本和近期对话会发送到该接口。此处填写的配置仅在当前页面保留。</p>
          <fieldset disabled={connected || connecting || testing}>
            <label>接口地址<input type="url" placeholder="https://你的服务/v1" value={dialogue.endpoint} maxLength={1024} onChange={event => updateDialogue('endpoint', event.target.value)} /></label>
            <label>模型 ID<input value={dialogue.model} maxLength={256} onChange={event => updateDialogue('model', event.target.value)} /></label>
            <label>API Key（可选）<input type="password" autoComplete="off" value={dialogue.api_key} maxLength={2048} onChange={event => updateDialogue('api_key', event.target.value)} /></label>
            <div className="live-buttons">
              <button type="button" className="live-secondary" disabled={!dialogueComplete} onClick={() => void testDialogue()}>{testing ? '正在测试' : '测试接口'}</button>
              <button type="button" className="live-secondary" disabled={!hasDialogue} onClick={() => { setDialogue(emptyDialogue); setTestResult(null); }}>清空</button>
            </div>
          </fieldset>
          {testResult && <p role="status" className={testResult.failed ? 'live-error' : undefined}>{testResult.text}</p>}
        </details>
        <div className="live-buttons">
          {connected ? <>
            <button className="live-primary" onClick={() => {
              for (const track of connection.current?.microphone.getAudioTracks() || []) track.enabled = muted;
              setMuted(!muted);
            }}>{muted ? <MicOff size={18} /> : <Mic size={18} />}{muted ? '打开麦克风' : '静音'}</button>
            <button className="live-secondary" onClick={stop}><Square size={15} />结束</button>
          </> : <button className="live-primary" onClick={() => void connect()} disabled={!canConnect}><Mic size={18} />{connecting ? '正在连接' : '开始对话'}</button>}
        </div>
        {(error || status?.error) && <p className="live-error" role="alert">{error || status?.error}</p>}
        {dialogueWarning && <p className="live-error" role="status">{dialogueWarning}</p>}
        <div className="live-dialog" aria-live="polite">
          <div><span>你</span><p>{transcript || (stage === 'unrecognized' ? stageLabels.unrecognized : micLabel)}</p></div>
          <div><span>洛洛</span><p>{reply || replyLabel}</p></div>
        </div>
        <dl className="live-metrics">
          <div><dt>说话时已开始准备回复</dt><dd>{early ? '是' : '—'}</dd></div>
          <div><dt>说完前收到首窗</dt><dd>{generatedEarly ? '是' : '—'}</dd></div>
          <div><dt>{playout === 'server' ? '说完 → 服务端开始播出' : '说完 → 洛洛开始回复'}</dt><dd>{seconds(delay)}{delay !== null && playout === 'waiting' ? ' · 等待中' : ''}</dd></div>
          <div><dt>说完 → 首个反应</dt><dd>{seconds(stageTimes.react)}</dd></div>
          <div><dt>语音结束检测</dt><dd>{seconds(timing?.endpointMs)}</dd></div>
          <div><dt>用户语音时长</dt><dd>{seconds(stageTimes.speech)}</dd></div>
          <div><dt>文本回复耗时</dt><dd>{seconds(stageTimes.dialogue)}</dd></div>
          <div><dt>文本转语音耗时（Piper）</dt><dd>{stageTimes.cached ? '预生成' : seconds(stageTimes.tts)}</dd></div>
          <div><dt>Vidu 画面生成耗时</dt><dd>{stageTimes.cached ? '预生成' : seconds(stageTimes.vidu)}</dd></div>
          <div><dt>Vidu 首窗耗时</dt><dd>{stageTimes.cached ? '预生成' : seconds(stageTimes.firstWindow)}</dd></div>
          <div><dt>开播时已生成帧数</dt><dd>{stageTimes.bufferedFrames === undefined ? '—' : `${stageTimes.bufferedFrames} / ${stageTimes.totalFrames}`}</dd></div>
          <div><dt>续播补帧</dt><dd>{stageTimes.heldFrames === undefined ? '—' : `${stageTimes.heldFrames} 帧`}</dd></div>
          <div><dt>确认说完 → 音视频入队</dt><dd>{seconds(timing?.queuedMs)}</dd></div>
        </dl>
      </section>
    </div>
  </main>;
}

createRoot(document.getElementById('root')!).render(<AvatarLive />);
