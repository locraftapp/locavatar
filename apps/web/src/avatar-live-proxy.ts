const mime = 'video/mp4; codecs="avc1.42C01F, mp4a.40.2"';
const playbackBufferSeconds = 0.4;

export type DialogueConfig = { endpoint: string; model: string; api_key: string };

export async function openProxyStream(options: {
  endpoint: string;
  language: string;
  dialogue: DialogueConfig | null;
  audio: AudioContext;
  microphone: MediaStream;
  player: HTMLVideoElement;
  onMessage: (event: string) => void;
  onConnected: () => void;
  onError: (message: string) => void;
}) {
  const { endpoint, language, dialogue, audio, microphone, player, onMessage, onConnected, onError } = options;
  if (!globalThis.MediaSource?.isTypeSupported(mime)) throw new Error('浏览器无法播放代理音视频流，请使用 Chromium 浏览器');
  await audio.audioWorklet.addModule('/assets/avatar-mic.js');
  if (audio.state === 'closed') return;

  const input = audio.createMediaStreamSource(microphone);
  const capture = new AudioWorkletNode(audio, 'avatar-microphone');
  const source = new MediaSource();
  const playbackUrl = URL.createObjectURL(source);
  const address = new URL(`${endpoint}/stream`, location.href);
  address.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  address.searchParams.set('language', language);
  address.searchParams.set('rate', String(audio.sampleRate));
  const socket = new WebSocket(address);
  socket.binaryType = 'arraybuffer';
  let buffer: SourceBuffer | undefined;
  let closed = false;
  let buffering = true;
  const pending: ArrayBuffer[] = [];

  function fail(message: string) {
    if (!closed) onError(message);
  }

  function drain() {
    if (!buffer || buffer.updating || closed) return;
    try {
      if (buffering && buffer.buffered.length) {
        for (let range = 0; range < buffer.buffered.length; range++) {
          const start = Math.max(buffer.buffered.start(range), player.currentTime);
          if (buffer.buffered.end(range) - start < playbackBufferSeconds) continue;
          buffering = false;
          if (start > player.currentTime) player.currentTime = start;
          void player.play().catch(error => {
            if (error.name !== 'AbortError') fail('浏览器未能开始播放数字人');
          });
          break;
        }
      }
      const start = buffer.buffered.length ? buffer.buffered.start(0) : 0;
      if (player.currentTime - start > 15) {
        buffer.remove(0, player.currentTime - 5);
      } else if (pending.length) {
        buffer.appendBuffer(pending.shift()!);
      }
    } catch {
      fail('代理音视频缓冲失败');
    }
  }

  const timer = window.setTimeout(() => fail('代理连接超时，未收到可播放的音视频'), 12000);
  function playing() {
    clearTimeout(timer);
    if (!closed) onConnected();
  }
  function waiting() {
    if (closed || player.paused || player.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA) return;
    player.pause();
    buffering = true;
    drain();
  }

  source.addEventListener('sourceopen', () => {
    if (closed) return;
    try {
      buffer = source.addSourceBuffer(mime);
      buffer.addEventListener('updateend', drain);
      buffer.addEventListener('error', () => fail('代理音视频解码失败'));
      drain();
    } catch {
      fail('无法初始化代理音视频播放器');
    }
  }, { once: true });
  socket.onopen = () => {
    if (dialogue) socket.send(JSON.stringify(dialogue));
    input.connect(capture);
    capture.connect(audio.destination);
  };
  socket.onmessage = ({ data }) => {
    if (closed) return;
    if (typeof data === 'string') {
      onMessage(data);
    } else if (pending.length >= 24) {
      fail('代理音视频缓冲积压，请重新连接');
    } else {
      pending.push(data);
      drain();
    }
  };
  socket.onclose = () => fail('代理音视频连接已断开');
  socket.onerror = () => fail('无法建立代理音视频连接');
  capture.port.onmessage = ({ data }) => {
    if (socket.readyState === WebSocket.OPEN && socket.bufferedAmount < 64000) socket.send(data);
  };
  player.addEventListener('playing', playing, { once: true });
  player.addEventListener('waiting', waiting);
  player.autoplay = false;
  player.src = playbackUrl;

  return () => {
    closed = true;
    clearTimeout(timer);
    player.removeEventListener('playing', playing);
    player.removeEventListener('waiting', waiting);
    player.autoplay = true;
    if (socket.readyState < WebSocket.CLOSING) socket.close();
    capture.port.close();
    input.disconnect();
    capture.disconnect();
    player.removeAttribute('src');
    player.load();
    URL.revokeObjectURL(playbackUrl);
  };
}
