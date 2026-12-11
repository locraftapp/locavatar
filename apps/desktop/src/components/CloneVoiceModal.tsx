import { useRef, useState } from "react";
import { Mic, Play, Square, Upload, X } from "lucide-react";
import { cloneVoiceDraft, previewClonedVoice, saveClonedVoice, VoiceEntry } from "../lib/api";
import { Locale, t } from "../lib/i18n";

interface CloneVoiceModalProps {
  endpoint: string;
  locale: Locale;
  onClose: () => void;
  onSaved: (voice: string, voices: VoiceEntry[]) => void;
}

export function CloneVoiceModal({ endpoint, locale, onClose, onSaved }: CloneVoiceModalProps) {
  const [cloneId, setCloneId] = useState<string | null>(null);
  const [durationS, setDurationS] = useState<number | null>(null);
  const [recording, setRecording] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [previewText, setPreviewText] = useState(
    locale === "zh" ? "你好，这是我克隆的新声音。" : "Hello, this is my newly cloned voice."
  );
  const [voiceName, setVoiceName] = useState("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  async function processAudioBlob(blob: Blob, filename: string) {
    setBusy(true);
    setError(null);
    try {
      const res = await cloneVoiceDraft(endpoint, blob, filename);
      setCloneId(res.clone_id);
      setDurationS(res.duration_s);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleToggleRecord() {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      return;
    }
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = () => {
        stream.getTracks().forEach((tr) => tr.stop());
        const blob = new Blob(chunksRef.current, { type: mr.mimeType || "audio/webm" });
        void processAudioBlob(blob, "mic-sample.webm");
      };
      recorderRef.current = mr;
      mr.start();
      setRecording(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handlePreview() {
    if (!cloneId || !previewText.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const wavBlob = await previewClonedVoice(endpoint, cloneId, previewText.trim());
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(wavBlob));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleSave() {
    if (!cloneId || !voiceName.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await saveClonedVoice(endpoint, cloneId, voiceName.trim());
      onSaved(res.voice, res.voices);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3 className="lc-card-title">{t(locale, "cloneTitle")}</h3>
          <button type="button" className="lc-icon-btn" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*,video/*"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void processAudioBlob(f, f.name);
            }}
          />
          <button
            type="button"
            className="lc-btn-secondary"
            style={{ flex: 1 }}
            disabled={busy || recording}
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={15} />
            <span>{t(locale, "cloneUpload")}</span>
          </button>

          <button
            type="button"
            className={recording ? "lc-btn-danger" : "lc-btn-secondary"}
            style={{ flex: 1 }}
            disabled={busy}
            onClick={() => void handleToggleRecord()}
          >
            {recording ? <Square size={14} /> : <Mic size={15} />}
            <span>{recording ? t(locale, "cloneStopRecord") : t(locale, "cloneRecord")}</span>
          </button>
        </div>

        {cloneId && (
          <div className="lc-badge success" style={{ alignSelf: "flex-start" }}>
            RVQ Encoded · {durationS?.toFixed(1)}s
          </div>
        )}

        <div className="lc-field">
          <label className="lc-label">{t(locale, "clonePreviewText")}</label>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              className="lc-input"
              value={previewText}
              onChange={(e) => setPreviewText(e.target.value)}
            />
            <button
              type="button"
              className="lc-btn-secondary"
              disabled={!cloneId || busy}
              onClick={() => void handlePreview()}
            >
              <Play size={14} />
              <span>{t(locale, "clonePreviewBtn")}</span>
            </button>
          </div>
        </div>

        {previewUrl && <audio controls src={previewUrl} style={{ width: "100%" }} />}

        <div className="lc-field">
          <label className="lc-label">{t(locale, "cloneNameLabel")}</label>
          <input
            className="lc-input"
            placeholder="e.g. Studio Speaker"
            value={voiceName}
            onChange={(e) => setVoiceName(e.target.value)}
          />
        </div>

        {error && (
          <div className="lc-badge danger" style={{ borderRadius: 8, padding: "8px 10px" }}>
            {error}
          </div>
        )}

        <div className="modal-footer">
          <button type="button" className="lc-btn-secondary" onClick={onClose}>
            {t(locale, "close")}
          </button>
          <button
            type="button"
            className="lc-btn-primary"
            disabled={!cloneId || !voiceName.trim() || busy}
            onClick={() => void handleSave()}
          >
            {t(locale, "cloneSaveBtn")}
          </button>
        </div>
      </div>
    </div>
  );
}
