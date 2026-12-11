import { useEffect, useRef, useState } from "react";
import { Mic, Play, Square, Upload, X } from "lucide-react";
import { cloneVoiceDraft, previewClonedVoice, saveClonedVoice, VoiceEntry } from "../lib/api";
import { blobToWav48kBytes } from "../lib/audio";
import { Locale, t } from "../lib/i18n";
import {
  isTauriEnv,
  mossCloneDraft,
  mossPreviewClone,
  mossSaveClone,
} from "../lib/platform";

interface CloneVoiceModalProps {
  endpoint: string;
  modelRoot: string;
  workDir: string;
  locale: Locale;
  onClose: () => void;
  onSaved: (voice: string, voices: VoiceEntry[]) => void;
}

export function CloneVoiceModal({
  endpoint,
  modelRoot,
  workDir,
  locale,
  onClose,
  onSaved,
}: CloneVoiceModalProps) {
  const [cloneId, setCloneId] = useState<string | null>(null);
  const [durationS, setDurationS] = useState<number | null>(null);
  const [frames, setFrames] = useState<number | null>(null);
  const [recording, setRecording] = useState(false);
  const [recordSec, setRecordSec] = useState(0);
  const [busyMode, setBusyMode] = useState<"idle" | "encoding" | "previewing" | "saving">("idle");
  const [error, setError] = useState<string | null>(null);
  const [previewText, setPreviewText] = useState(
    locale === "zh"
      ? "你好，这是我刚刚克隆的新声音，请多指教。"
      : "Hello! This is my newly cloned voice for the live avatar."
  );
  const [voiceName, setVoiceName] = useState("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const busy = busyMode !== "idle";

  async function processAudioBlob(blob: Blob, filename: string) {
    setBusyMode("encoding");
    setError(null);
    try {
      const wavBytes = await blobToWav48kBytes(blob);
      const res = isTauriEnv()
        ? await mossCloneDraft(modelRoot, workDir, wavBytes)
        : await cloneVoiceDraft(
            endpoint,
            new Blob([wavBytes as unknown as BlobPart], { type: "audio/wav" }),
            filename.replace(/\.[^.]+$/, "") + ".wav"
          );
      setCloneId(res.clone_id);
      setDurationS(res.duration_s);
      setFrames(res.frames);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyMode("idle");
    }
  }

  async function handleToggleRecord() {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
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
      setRecordSec(0);
      timerRef.current = window.setInterval(() => {
        setRecordSec((s) => {
          if (s + 1 >= 15) {
            mr.stop();
            setRecording(false);
            if (timerRef.current !== null) {
              window.clearInterval(timerRef.current);
              timerRef.current = null;
            }
            return 15;
          }
          return s + 1;
        });
      }, 1000);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handlePreview() {
    if (!cloneId || !previewText.trim()) return;
    setBusyMode("previewing");
    setError(null);
    try {
      const wavBlob = isTauriEnv()
        ? await mossPreviewClone(modelRoot, workDir, cloneId, previewText.trim())
        : await previewClonedVoice(endpoint, cloneId, previewText.trim());
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(wavBlob));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyMode("idle");
    }
  }

  async function handleSave() {
    if (!cloneId || !voiceName.trim()) return;
    setBusyMode("saving");
    setError(null);
    try {
      const res = isTauriEnv()
        ? await mossSaveClone(modelRoot, workDir, cloneId, voiceName.trim())
        : await saveClonedVoice(endpoint, cloneId, voiceName.trim());
      onSaved(res.voice, res.voices);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyMode("idle");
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

        <p className="page-subtitle" style={{ marginTop: -4 }}>
          {t(locale, "cloneHint")}
        </p>

        <div style={{ display: "flex", gap: 8 }}>
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*,video/*"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void processAudioBlob(f, f.name);
              e.target.value = "";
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
            <span>{busyMode === "encoding" ? t(locale, "cloneEncoding") : t(locale, "cloneUpload")}</span>
          </button>

          <button
            type="button"
            className={recording ? "lc-btn-danger" : "lc-btn-secondary"}
            style={{ flex: 1 }}
            disabled={busy}
            onClick={() => void handleToggleRecord()}
          >
            {recording ? <Square size={14} /> : <Mic size={15} />}
            <span>
              {recording ? `${t(locale, "cloneStopRecord")} (${recordSec}s)` : t(locale, "cloneRecord")}
            </span>
          </button>
        </div>

        {cloneId && (
          <div className="lc-badge success" style={{ alignSelf: "flex-start" }}>
            RVQ Encoded · {durationS?.toFixed(1)}s{frames ? ` · ${frames} frames` : ""}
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
              <span>
                {busyMode === "previewing" ? t(locale, "clonePreviewing") : t(locale, "clonePreviewBtn")}
              </span>
            </button>
          </div>
        </div>

        {previewUrl && <audio controls autoPlay src={previewUrl} style={{ width: "100%" }} />}

        <div className="lc-field">
          <label className="lc-label">{t(locale, "cloneNameLabel")}</label>
          <input
            className="lc-input"
            placeholder={t(locale, "cloneNamePlaceholder")}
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
