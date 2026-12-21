export type DialogueMode = "text" | "voice";
export type MicIssue = "missing" | "denied" | "unavailable" | "disconnected" | "recognizer";
type Selection = { mode: DialogueMode; reason?: MicIssue };

// getUserMedia has no abort signal: a permission dialog can outlive its call.
export class DialogueInput {
  stream: MediaStream | null = null;
  private generation = 0;
  private readonly request: () => Promise<MediaStream>;

  constructor(request = () => navigator.mediaDevices.getUserMedia({ audio: true })) {
    this.request = request;
  }

  reset() {
    this.generation++;
    const stream = this.stream;
    this.stream = null;
    stream?.getTracks().forEach((track) => track.stop());
  }

  async select(mode: DialogueMode, onLost?: () => void): Promise<Selection | null> {
    this.reset();
    if (mode === "text") return { mode };
    const generation = this.generation;
    try {
      const stream = await this.request();
      if (generation !== this.generation) {
        stream.getTracks().forEach((track) => track.stop());
        return null;
      }
      const audio = stream.getAudioTracks().find((track) => track.readyState === "live");
      if (!audio) {
        stream.getTracks().forEach((track) => track.stop());
        return { mode: "text", reason: "missing" };
      }
      this.stream = stream;
      audio.addEventListener("ended", () => {
        if (generation !== this.generation) return;
        this.reset();
        onLost?.();
      }, { once: true });
      return { mode };
    } catch (error) {
      if (generation !== this.generation) return null;
      const name = error instanceof Error ? error.name : "";
      const reason = name === "NotAllowedError" || name === "SecurityError"
        ? "denied" : name === "NotFoundError" ? "missing" : "unavailable";
      return { mode: "text", reason };
    }
  }
}
