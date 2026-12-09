class AvatarMicrophone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samplesPerMessage = Math.floor(sampleRate / 50);
    this.samples = new Int16Array(this.samplesPerMessage);
    this.offset = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    for (const sample of channel) {
      this.samples[this.offset++] = Math.round(Math.max(-1, Math.min(1, sample)) * 32767);
      if (this.offset === this.samplesPerMessage) {
        this.port.postMessage(this.samples.buffer, [this.samples.buffer]);
        this.samples = new Int16Array(this.samplesPerMessage);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor('avatar-microphone', AvatarMicrophone);
