import { useState } from "react";
import { CheckCircle2, Plus, Trash2, X } from "lucide-react";
import { LlmModelConfig, testLlmModel } from "../lib/api";
import { Locale, t } from "../lib/i18n";

interface LlmModelsModalProps {
  endpoint: string;
  locale: Locale;
  models: LlmModelConfig[];
  onChange: (next: LlmModelConfig[]) => void;
  onClose: () => void;
}

export function LlmModelsModal({
  endpoint,
  locale,
  models,
  onChange,
  onClose,
}: LlmModelsModalProps) {
  const [name, setName] = useState("");
  const [baseUrl, setBaseUrl] = useState("https://api.openai.com/v1");
  const [modelId, setModelId] = useState("gpt-4o-mini");
  const [apiKey, setApiKey] = useState("");
  const [testResult, setTestResult] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

  async function handleTest() {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await testLlmModel(endpoint, {
        endpoint: baseUrl.trim(),
        model: modelId.trim(),
        api_key: apiKey.trim(),
      });
      setTestResult(`OK (${res.milliseconds} ms): ${res.reply}`);
    } catch (e) {
      setTestResult(`Error: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setTesting(false);
    }
  }

  function handleAdd() {
    if (!name.trim() || !baseUrl.trim() || !modelId.trim()) return;
    const next: LlmModelConfig = {
      id: `llm-${Date.now()}`,
      name: name.trim(),
      endpoint: baseUrl.trim(),
      model: modelId.trim(),
      api_key: apiKey.trim(),
    };
    onChange([...models, next]);
    setName("");
    setApiKey("");
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3 className="lc-card-title">{t(locale, "llmModalTitle")}</h3>
          <button type="button" className="lc-icon-btn" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        {models.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {models.map((m) => (
              <div
                key={m.id}
                className="lc-card"
                style={{ padding: "10px 12px", flexDirection: "row", alignItems: "center" }}
              >
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontWeight: 600 }}>{m.name}</div>
                  <div className="page-subtitle" style={{ marginTop: 2 }}>
                    {m.model} · {m.endpoint}
                  </div>
                </div>
                <button
                  type="button"
                  className="lc-icon-btn"
                  onClick={() => onChange(models.filter((item) => item.id !== m.id))}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="lc-field">
          <label className="lc-label">{t(locale, "llmName")}</label>
          <input
            className="lc-input"
            placeholder="e.g. Local vLLM / GPT-4o-mini"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </div>

        <div className="lc-field">
          <label className="lc-label">{t(locale, "llmBaseUrl")}</label>
          <input
            className="lc-input"
            value={baseUrl}
            onChange={(e) => setBaseUrl(e.target.value)}
          />
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
          <div className="lc-field">
            <label className="lc-label">{t(locale, "llmModelId")}</label>
            <input
              className="lc-input"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
            />
          </div>
          <div className="lc-field">
            <label className="lc-label">{t(locale, "llmApiKey")}</label>
            <input
              className="lc-input"
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
            />
          </div>
        </div>

        {testResult && (
          <div className="mono-log-box" style={{ maxHeight: 90 }}>
            {testResult}
          </div>
        )}

        <div className="modal-footer">
          <button
            type="button"
            className="lc-btn-secondary"
            disabled={testing || !baseUrl.trim() || !modelId.trim()}
            onClick={() => void handleTest()}
          >
            <CheckCircle2 size={14} />
            <span>{t(locale, "llmTest")}</span>
          </button>
          <button
            type="button"
            className="lc-btn-primary"
            disabled={!name.trim() || !baseUrl.trim() || !modelId.trim()}
            onClick={handleAdd}
          >
            <Plus size={15} />
            <span>{t(locale, "llmAdd")}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
