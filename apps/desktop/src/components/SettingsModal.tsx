import { ReactNode, useState } from "react";
import {
  Bot,
  Box,
  CheckCircle2,
  Cpu,
  Mic2,
  Plus,
  Server,
  Trash2,
  X,
} from "lucide-react";
import { LlmModelConfig, testLlmModel, VoiceEntry } from "../lib/api";
import { Locale, t } from "../lib/i18n";
import { PlatformInfo } from "../lib/platform";
import { ModelsView } from "../views/ModelsView";
import { LauncherConfig, SettingsView } from "../views/SettingsView";
import { VoicesView } from "../views/VoicesView";

export type SettingsTab = "models" | "llm" | "voices" | "engine";

interface SettingsModalProps {
  initialTab?: SettingsTab;
  locale: Locale;
  endpoint: string;
  onChangeEndpoint: (ep: string) => void;
  modelRoot: string;
  onChangeModelRoot: (next: string) => void;
  h3ModelRoot: string;
  onChangeH3ModelRoot: (next: string) => void;
  wearactModelRoot?: string;
  onChangeWearactModelRoot?: (next: string) => void;
  loxiModelRoot?: string;
  onChangeLoxiModelRoot?: (next: string) => void;
  onModelsChanged?: () => void;
  launcher: LauncherConfig;
  onChangeLauncher: (cfg: LauncherConfig) => void;
  llmModels: LlmModelConfig[];
  onChangeLlmModels: (models: LlmModelConfig[]) => void;
  selectedLlmId: string;
  onSelectLlmId: (id: string) => void;
  voices: VoiceEntry[];
  activeVoice: string;
  mossReady: boolean;
  mossError: string | null;
  onSelectVoice: (id: string) => Promise<void> | void;
  onRefreshVoices: () => void;
  platform: PlatformInfo;
  onClose: () => void;
}

export function SettingsModal({
  initialTab = "models",
  locale,
  endpoint,
  onChangeEndpoint,
  modelRoot,
  onChangeModelRoot,
  h3ModelRoot,
  onChangeH3ModelRoot,
  wearactModelRoot = "",
  onChangeWearactModelRoot,
  loxiModelRoot = "",
  onChangeLoxiModelRoot,
  onModelsChanged,
  launcher,
  onChangeLauncher,
  llmModels,
  onChangeLlmModels,
  selectedLlmId,
  onSelectLlmId,
  voices,
  activeVoice,
  mossReady,
  mossError,
  onSelectVoice,
  onRefreshVoices,
  platform,
  onClose,
}: SettingsModalProps) {
  const [tab, setTab] = useState<SettingsTab>(initialTab);

  // LLM editor state
  const [name, setName] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [modelId, setModelId] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<string | null>(null);
  const [testErr, setTestErr] = useState<string | null>(null);

  async function handleTestLlm() {
    if (!baseUrl.trim() || !modelId.trim()) return;
    setTesting(true);
    setTestResult(null);
    setTestErr(null);
    try {
      const res = await testLlmModel(endpoint, {
        endpoint: baseUrl.trim(),
        model: modelId.trim(),
        api_key: apiKey.trim(),
      });
      setTestResult(`OK (${Math.round(res.milliseconds)} ms): ${res.reply}`);
    } catch (e) {
      setTestErr(e instanceof Error ? e.message : String(e));
    } finally {
      setTesting(false);
    }
  }

  function handleAddLlm() {
    if (!baseUrl.trim() || !modelId.trim()) return;
    const next: LlmModelConfig = {
      id: `llm_${Date.now()}`,
      name: name.trim() || modelId.trim(),
      endpoint: baseUrl.trim(),
      model: modelId.trim(),
      api_key: apiKey.trim(),
    };
    onChangeLlmModels([...llmModels, next]);
    onSelectLlmId(next.id);
    setName("");
    setBaseUrl("");
    setModelId("");
    setApiKey("");
    setTestResult(null);
    setTestErr(null);
  }

  function handleRemoveLlm(id: string) {
    onChangeLlmModels(llmModels.filter((m) => m.id !== id));
    if (selectedLlmId === id) {
      onSelectLlmId("");
    }
  }

  const tabs: { id: SettingsTab; label: string; icon: ReactNode; badge?: string }[] = [
    {
      id: "models",
      label: locale === "zh" ? "模型管理" : "Models",
      icon: <Box size={15} />,
    },
    {
      id: "llm",
      label: locale === "zh" ? "LLM 接口" : "LLM APIs",
      icon: <Bot size={15} />,
      badge: llmModels.length > 0 ? String(llmModels.length) : undefined,
    },
    {
      id: "voices",
      label: locale === "zh" ? "音色库" : "Voices",
      icon: <Mic2 size={15} />,
      badge: voices.length > 0 ? String(voices.length) : undefined,
    },
    {
      id: "engine",
      label: locale === "zh" ? "引擎与服务" : "Engine",
      icon: <Server size={15} />,
    },
  ];

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="settings-sheet" onClick={(e) => e.stopPropagation()}>
        <header className="settings-sheet-header">
          <div className="settings-sheet-tabs">
            {tabs.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`settings-tab-btn ${tab === item.id ? "active" : ""}`}
                onClick={() => setTab(item.id)}
              >
                {item.icon}
                <span>{item.label}</span>
                {item.badge && <span className="settings-tab-badge">{item.badge}</span>}
              </button>
            ))}
          </div>

          <div className="settings-sheet-meta">
            <span className="settings-hw-chip" title={platform.gpu_summary}>
              <Cpu size={13} />
              <span>{platform.gpu_summary}</span>
            </span>
            <button type="button" className="lc-icon-btn" onClick={onClose} aria-label={t(locale, "close")}>
              <X size={16} />
            </button>
          </div>
        </header>

        <div className="settings-sheet-body lc-scroll">
          {tab === "models" && (
            <ModelsView
              locale={locale}
              modelRoot={modelRoot}
              onChangeModelRoot={onChangeModelRoot}
              h3ModelRoot={h3ModelRoot}
              onChangeH3ModelRoot={onChangeH3ModelRoot}
              wearactModelRoot={wearactModelRoot}
              onChangeWearactModelRoot={onChangeWearactModelRoot}
              loxiModelRoot={loxiModelRoot}
              onChangeLoxiModelRoot={onChangeLoxiModelRoot}
              platform={platform}
              onModelsChanged={onModelsChanged}
              onOpenEngineSettings={() => setTab("engine")}
            />
          )}

          {tab === "llm" && (
            <div className="settings-llm-pane">
              <div className="page-header">
                <div>
                  <h1 className="page-title">{t(locale, "llmModalTitle")}</h1>
                  <p className="page-subtitle">
                    {locale === "zh"
                      ? "添加、测试并切换兼容 OpenAI Chat Completions (/v1) 的对话模型"
                      : "Add, test, and select OpenAI-compatible (/v1) dialogue models"}
                  </p>
                </div>
              </div>

              {llmModels.length > 0 && (
                <div className="lc-card" style={{ marginTop: 14 }}>
                  <div className="lc-card-header">
                    <h2 className="lc-card-title">
                      {locale === "zh" ? "已添加的对话模型" : "Saved LLM Models"}
                    </h2>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    {llmModels.map((m) => {
                      const active = selectedLlmId === m.id;
                      return (
                        <div
                          key={m.id}
                          className={`subcomponent-row ${active ? "llm-row-active" : ""}`}
                        >
                          <div style={{ minWidth: 0 }}>
                            <div style={{ fontWeight: 600, fontSize: 13 }}>{m.name}</div>
                            <div className="page-subtitle" style={{ marginTop: 2 }}>
                              {m.model} · {m.endpoint}
                            </div>
                          </div>
                          <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                            <button
                              type="button"
                              className={active ? "lc-btn-secondary" : "lc-btn-primary"}
                              disabled={active}
                              onClick={() => onSelectLlmId(m.id)}
                            >
                              {active
                                ? locale === "zh"
                                  ? "当前已选"
                                  : "Active"
                                : locale === "zh"
                                  ? "选用"
                                  : "Use"}
                            </button>
                            <button
                              type="button"
                              className="lc-btn-danger"
                              onClick={() => handleRemoveLlm(m.id)}
                              title={locale === "zh" ? "删除" : "Delete"}
                            >
                              <Trash2 size={14} />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="lc-card" style={{ marginTop: 14 }}>
                <div className="lc-card-header">
                  <h2 className="lc-card-title">
                    {locale === "zh" ? "添加新模型" : "Add New Model"}
                  </h2>
                </div>

                <div className="lc-field">
                  <label className="lc-label">{t(locale, "llmName")}</label>
                  <input
                    className="lc-input"
                    placeholder="DeepSeek Chat / Qwen"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                  />
                </div>

                <div className="lc-field">
                  <label className="lc-label">{t(locale, "llmBaseUrl")}</label>
                  <input
                    className="lc-input"
                    placeholder="https://api.deepseek.com/v1"
                    value={baseUrl}
                    onChange={(e) => setBaseUrl(e.target.value)}
                  />
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                  <div className="lc-field">
                    <label className="lc-label">{t(locale, "llmModelId")}</label>
                    <input
                      className="lc-input"
                      placeholder="deepseek-chat"
                      value={modelId}
                      onChange={(e) => setModelId(e.target.value)}
                    />
                  </div>
                  <div className="lc-field">
                    <label className="lc-label">{t(locale, "llmApiKey")}</label>
                    <input
                      className="lc-input"
                      type="password"
                      placeholder="sk-..."
                      value={apiKey}
                      onChange={(e) => setApiKey(e.target.value)}
                    />
                  </div>
                </div>

                {testResult && (
                  <div className="lc-badge success" style={{ borderRadius: 8, padding: "8px 10px" }}>
                    <CheckCircle2 size={14} />
                    <span>{testResult}</span>
                  </div>
                )}
                {testErr && (
                  <div className="lc-badge danger" style={{ borderRadius: 8, padding: "8px 10px" }}>
                    {testErr}
                  </div>
                )}

                <div style={{ display: "flex", gap: 8 }}>
                  <button
                    type="button"
                    className="lc-btn-secondary"
                    disabled={testing || !baseUrl.trim() || !modelId.trim()}
                    onClick={() => void handleTestLlm()}
                  >
                    {t(locale, "llmTest")}
                  </button>
                  <button
                    type="button"
                    className="lc-btn-primary"
                    disabled={!baseUrl.trim() || !modelId.trim()}
                    onClick={handleAddLlm}
                  >
                    <Plus size={14} />
                    <span>{t(locale, "llmAdd")}</span>
                  </button>
                </div>
              </div>
            </div>
          )}

          {tab === "voices" && (
            <VoicesView
              endpoint={endpoint}
              modelRoot={modelRoot}
              workDir={launcher.workDir}
              locale={locale}
              voices={voices}
              activeVoice={activeVoice}
              mossReady={mossReady}
              mossError={mossError}
              onSelectVoice={onSelectVoice}
              onRefreshVoices={onRefreshVoices}
              onOpenModels={() => setTab("models")}
            />
          )}

          {tab === "engine" && (
            <SettingsView
              locale={locale}
              endpoint={endpoint}
              onChangeEndpoint={onChangeEndpoint}
              modelRoot={modelRoot}
              onChangeModelRoot={onChangeModelRoot}
              h3ModelRoot={h3ModelRoot}
              onChangeH3ModelRoot={onChangeH3ModelRoot}
              wearactModelRoot={wearactModelRoot}
              onChangeWearactModelRoot={onChangeWearactModelRoot}
              loxiModelRoot={loxiModelRoot}
              onChangeLoxiModelRoot={onChangeLoxiModelRoot}
              launcher={launcher}
              onChangeLauncher={onChangeLauncher}
            />
          )}
        </div>
      </div>
    </div>
  );
}
