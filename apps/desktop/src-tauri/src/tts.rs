use crate::sentencepiece::SentencePieceTokenizer;
use ndarray::{Array1, Array2, Array3, Array4};
use ort::session::Session;
use ort::value::Tensor;
use rand::Rng;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const AUDIO_START_TOKEN_ID: i32 = 6;
const AUDIO_END_TOKEN_ID: i32 = 7;
const AUDIO_USER_SLOT_TOKEN_ID: i32 = 8;
const AUDIO_ASSISTANT_SLOT_TOKEN_ID: i32 = 9;
const AUDIO_PAD_TOKEN_ID: i32 = 1024;
const N_VQ: usize = 16;
const ROW_WIDTH: usize = 17;
const GLOBAL_LAYERS: usize = 12;
const MAX_NEW_FRAMES: usize = 375;
const CHUNK_TOKENS: usize = 75;
pub const TTS_SAMPLE_RATE: u32 = 48000;

#[derive(Clone, Serialize, Deserialize)]
pub struct VoiceInfo {
    pub id: String,
    pub label: String,
    pub group: Option<String>,
    pub gender: Option<String>,
    pub language: Option<String>,
    pub cloned: bool,
}

pub fn parse_voice_group(group: Option<&str>) -> (Option<String>, Option<String>) {
    let Some(g) = group else {
        return (None, None);
    };
    let low = g.to_ascii_lowercase();
    let gender = if low.contains("custom") || low.contains("cloned") {
        Some("cloned".to_string())
    } else if low.contains("female") {
        Some("female".to_string())
    } else if low.contains("male") {
        Some("male".to_string())
    } else {
        None
    };
    let language = if low.contains("chinese") || low.starts_with("zh") || low.starts_with("cn") {
        Some("zh".to_string())
    } else if low.contains("english") || low.starts_with("en") {
        Some("en".to_string())
    } else if low.contains("japanese") || low.starts_with("ja") || low.starts_with("jp") {
        Some("ja".to_string())
    } else {
        None
    };
    (gender, language)
}

#[derive(Deserialize)]
struct ManifestJson {
    prompt_templates: PromptTemplates,
    builtin_voices: Vec<BuiltinVoice>,
}

#[derive(Deserialize)]
struct PromptTemplates {
    user_prompt_prefix_token_ids: Vec<i32>,
    user_prompt_after_reference_token_ids: Vec<i32>,
    assistant_prompt_prefix_token_ids: Vec<i32>,
}

#[derive(Deserialize)]
struct BuiltinVoice {
    voice: String,
    display_name: Option<String>,
    group: Option<String>,
    prompt_audio_codes: Vec<Vec<i32>>,
}

#[derive(Deserialize)]
struct ModelYaml {
    voices: Option<Vec<String>>,
    default_voice: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct CustomVoiceFile {
    #[serde(alias = "key")]
    voice: String,
    #[serde(alias = "name")]
    label: String,
    codes: Vec<Vec<i32>>,
}

pub struct MossTts {
    prefill: Session,
    decode_step: Session,
    sampler: Session,
    decode_full: Session,
    encode: Option<Session>,
    tokenizer: SentencePieceTokenizer,
    templates: PromptTemplates,
    voices: HashMap<String, (VoiceInfo, Vec<Vec<i32>>)>,
    voice_order: Vec<String>,
    pub default_voice: String,
    voices_dir: PathBuf,
}

fn make_row(token_id: i32, codes: Option<&[i32]>) -> [i32; ROW_WIDTH] {
    let mut row = [AUDIO_PAD_TOKEN_ID; ROW_WIDTH];
    row[0] = token_id;
    if let Some(c) = codes {
        for i in 0..N_VQ.min(c.len()) {
            row[i + 1] = c[i];
        }
    }
    row
}

fn normalize_tts_text(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim().to_string();
    if trimmed.is_empty() {
        return trimmed;
    }
    let has_cjk = Regex::new(r"[\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]").unwrap().is_match(&trimmed);
    if has_cjk {
        let last = trimmed.chars().last().unwrap();
        if !".!?;。！？；，、“”‘’）》".contains(last) {
            return format!("{}。", trimmed);
        }
        return trimmed;
    }
    let mut chars: Vec<char> = trimmed.chars().collect();
    if let Some(first) = chars.first_mut() {
        if first.is_ascii_lowercase() {
            *first = first.to_ascii_uppercase();
        }
    }
    let mut out: String = chars.into_iter().collect();
    if let Some(last) = out.chars().last() {
        if last.is_alphanumeric() {
            out.push('.');
        }
    }
    out
}

impl MossTts {
    pub fn load(moss_dir: &Path, voices_dir: &Path) -> Result<Self, String> {
        let tts_dir = moss_dir.join("MOSS-TTS-Nano-100M-ONNX");
        let codec_dir = moss_dir.join("MOSS-Audio-Tokenizer-Nano-ONNX");

        let manifest_str = std::fs::read_to_string(tts_dir.join("browser_poc_manifest.json"))
            .map_err(|e| format!("Read browser_poc_manifest.json failed: {}", e))?;
        let manifest: ManifestJson =
            serde_json::from_str(&manifest_str).map_err(|e| e.to_string())?;

        let yaml_cfg: Option<ModelYaml> = std::fs::read_to_string(moss_dir.join("model.yaml"))
            .ok()
            .and_then(|s| serde_yaml::from_str(&s).ok());

        let tokenizer = SentencePieceTokenizer::load(&tts_dir.join("tokenizer.model"))?;

        let build_sess = |p: PathBuf, threads: usize| -> Result<Session, String> {
            Session::builder()
                .map_err(|e| e.to_string())?
                .with_intra_threads(threads)
                .map_err(|e| e.to_string())?
                .commit_from_file(&p)
                .map_err(|e| format!("Load ONNX {} failed: {}", p.display(), e))
        };

        let prefill = build_sess(tts_dir.join("moss_tts_prefill.onnx"), 4)?;
        let decode_step = build_sess(tts_dir.join("moss_tts_decode_step.onnx"), 4)?;
        let sampler = build_sess(tts_dir.join("moss_tts_local_fixed_sampled_frame.onnx"), 2)?;
        let decode_full = build_sess(codec_dir.join("moss_audio_tokenizer_decode_full.onnx"), 4)?;
        let encode_path = codec_dir.join("moss_audio_tokenizer_encode.onnx");
        let encode = if encode_path.exists() {
            build_sess(encode_path, 2).ok()
        } else {
            None
        };

        let whitelist = yaml_cfg.as_ref().and_then(|y| y.voices.as_ref());
        let mut voices = HashMap::new();
        let mut voice_order = Vec::new();

        for bv in manifest.builtin_voices {
            if let Some(wl) = whitelist {
                if !wl.contains(&bv.voice) {
                    continue;
                }
            }
            let (gender, language) = parse_voice_group(bv.group.as_deref());
            let info = VoiceInfo {
                id: bv.voice.clone(),
                label: bv.display_name.unwrap_or_else(|| bv.voice.clone()),
                group: bv.group,
                gender,
                language,
                cloned: false,
            };
            voice_order.push(bv.voice.clone());
            voices.insert(bv.voice, (info, bv.prompt_audio_codes));
        }

        std::fs::create_dir_all(voices_dir).map_err(|e| e.to_string())?;
        if let Ok(entries) = std::fs::read_dir(voices_dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(txt) = std::fs::read_to_string(&p) {
                        if let Ok(cv) = serde_json::from_str::<CustomVoiceFile>(&txt) {
                            let info = VoiceInfo {
                                id: cv.voice.clone(),
                                label: cv.label,
                                group: Some("custom".to_string()),
                                gender: Some("cloned".to_string()),
                                language: None,
                                cloned: true,
                            };
                            if !voices.contains_key(&cv.voice) {
                                voice_order.push(cv.voice.clone());
                            }
                            voices.insert(cv.voice, (info, cv.codes));
                        }
                    }
                }
            }
        }

        let default_voice = yaml_cfg
            .and_then(|y| y.default_voice)
            .filter(|v| voices.contains_key(v))
            .or_else(|| voice_order.first().cloned())
            .ok_or_else(|| "No voices available in MOSS-TTS manifest".to_string())?;

        Ok(Self {
            prefill,
            decode_step,
            sampler,
            decode_full,
            encode,
            tokenizer,
            templates: manifest.prompt_templates,
            voices,
            voice_order,
            default_voice,
            voices_dir: voices_dir.to_path_buf(),
        })
    }

    pub fn list_voices_fast(moss_dir: &Path, voices_dir: &Path) -> Result<(Vec<VoiceInfo>, String), String> {
        let tts_dir = moss_dir.join("MOSS-TTS-Nano-100M-ONNX");
        let manifest_str = std::fs::read_to_string(tts_dir.join("browser_poc_manifest.json"))
            .map_err(|e| format!("Read browser_poc_manifest.json failed: {}", e))?;
        let manifest: ManifestJson =
            serde_json::from_str(&manifest_str).map_err(|e| e.to_string())?;

        let yaml_cfg: Option<ModelYaml> = std::fs::read_to_string(moss_dir.join("model.yaml"))
            .ok()
            .and_then(|s| serde_yaml::from_str(&s).ok());

        let whitelist = yaml_cfg.as_ref().and_then(|y| y.voices.as_ref());
        let mut voices_map: HashMap<String, VoiceInfo> = HashMap::new();
        let mut order: Vec<String> = Vec::new();

        for bv in manifest.builtin_voices {
            if let Some(wl) = whitelist {
                if !wl.contains(&bv.voice) {
                    continue;
                }
            }
            let (gender, language) = parse_voice_group(bv.group.as_deref());
            let info = VoiceInfo {
                id: bv.voice.clone(),
                label: bv.display_name.unwrap_or_else(|| bv.voice.clone()),
                group: bv.group,
                gender,
                language,
                cloned: false,
            };
            order.push(bv.voice.clone());
            voices_map.insert(bv.voice, info);
        }

        if let Ok(entries) = std::fs::read_dir(voices_dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(txt) = std::fs::read_to_string(&p) {
                        if let Ok(cv) = serde_json::from_str::<CustomVoiceFile>(&txt) {
                            let info = VoiceInfo {
                                id: cv.voice.clone(),
                                label: cv.label,
                                group: Some("custom".to_string()),
                                gender: Some("cloned".to_string()),
                                language: None,
                                cloned: true,
                            };
                            if !voices_map.contains_key(&cv.voice) {
                                order.push(cv.voice.clone());
                            }
                            voices_map.insert(cv.voice, info);
                        }
                    }
                }
            }
        }

        let default_voice = yaml_cfg
            .and_then(|y| y.default_voice)
            .filter(|v| voices_map.contains_key(v))
            .or_else(|| order.first().cloned())
            .unwrap_or_default();

        let list = order
            .into_iter()
            .filter_map(|id| voices_map.remove(&id))
            .collect();
        Ok((list, default_voice))
    }

    pub fn delete_custom_voice(&mut self, id: &str) -> Result<(), String> {
        let is_cloned = self.voices.get(id).map(|(i, _)| i.cloned).unwrap_or(false);
        if !is_cloned {
            return Err("Built-in voices cannot be deleted".to_string());
        }
        let file_path = self.voices_dir.join(format!("{}.json", id));
        if file_path.exists() {
            let _ = std::fs::remove_file(&file_path);
        }
        self.voices.remove(id);
        self.voice_order.retain(|v| v != id);
        Ok(())
    }

    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voice_order
            .iter()
            .filter_map(|id| self.voices.get(id).map(|(info, _)| info.clone()))
            .collect()
    }

    pub fn encode_reference(&mut self, stereo_48k_f32: &[f32]) -> Result<Vec<Vec<i32>>, String> {
        let enc = self
            .encode
            .as_mut()
            .ok_or_else(|| "Audio tokenizer encoder model is not present".to_string())?;

        let samples_per_ch = stereo_48k_f32.len() / 2;
        if samples_per_ch < TTS_SAMPLE_RATE as usize {
            return Err("Reference audio must be at least 1.0 second".to_string());
        }
        let max_samples = (TTS_SAMPLE_RATE as usize) * 15;
        let used = samples_per_ch.min(max_samples);

        let mut planar = Array3::<f32>::zeros((1, 2, used));
        for i in 0..used {
            planar[[0, 0, i]] = stereo_48k_f32[i * 2].clamp(-1.0, 1.0);
            planar[[0, 1, i]] = stereo_48k_f32[i * 2 + 1].clamp(-1.0, 1.0);
        }
        let len_arr = Array1::from_vec(vec![used as i32]);

        let wav_val = Tensor::from_array(planar).map_err(|e| e.to_string())?;
        let len_val = Tensor::from_array(len_arr).map_err(|e| e.to_string())?;
        let out = enc
            .run(ort::inputs!["waveform" => wav_val, "input_lengths" => len_val])
            .map_err(|e| format!("Encode reference failed: {}", e))?;

        let (shape, codes_slice) = out["audio_codes"]
            .try_extract_tensor::<i32>()
            .map_err(|e| e.to_string())?;
        let (_, len_slice) = out["audio_code_lengths"]
            .try_extract_tensor::<i32>()
            .map_err(|e| e.to_string())?;

        let frames = len_slice.first().copied().unwrap_or(shape[1] as i32) as usize;
        let mut result = Vec::with_capacity(frames);
        if shape.len() == 3 && shape[1] as usize == N_VQ && shape[2] as usize >= frames {
            // [1, N_VQ, T] layout
            let t_stride = shape[2] as usize;
            for f in 0..frames {
                let mut frame = Vec::with_capacity(N_VQ);
                for cb in 0..N_VQ {
                    frame.push(codes_slice[cb * t_stride + f]);
                }
                result.push(frame);
            }
        } else {
            // [1, T, N_VQ] layout
            for f in 0..frames {
                let base = f * N_VQ;
                result.push(codes_slice[base..base + N_VQ].to_vec());
            }
        }
        Ok(result)
    }

    pub fn save_custom_voice(&mut self, id: String, label: String, codes: Vec<Vec<i32>>) -> Result<VoiceInfo, String> {
        let file_path = self.voices_dir.join(format!("{}.json", id));
        let payload = CustomVoiceFile {
            voice: id.clone(),
            label: label.clone(),
            codes: codes.clone(),
        };
        std::fs::write(&file_path, serde_json::to_string(&payload).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        let info = VoiceInfo {
            id: id.clone(),
            label,
            group: Some("custom".to_string()),
            gender: Some("cloned".to_string()),
            language: None,
            cloned: true,
        };
        if !self.voices.contains_key(&id) {
            self.voice_order.push(id.clone());
        }
        self.voices.insert(id, (info.clone(), codes));
        Ok(info)
    }

    fn split_chunks(&self, text: &str) -> Vec<String> {
        let norm = normalize_tts_text(text);
        if norm.is_empty() {
            return Vec::new();
        }
        let mut sentences = Vec::new();
        let mut cur = String::new();
        for ch in norm.chars() {
            cur.push(ch);
            if ".!?;。！？；".contains(ch) {
                let s = cur.trim().to_string();
                if !s.is_empty() {
                    sentences.push(s);
                }
                cur.clear();
            }
        }
        if !cur.trim().is_empty() {
            sentences.push(cur.trim().to_string());
        }

        let mut chunks = Vec::new();
        let mut buf = String::new();
        for sent in sentences {
            let cand = if buf.is_empty() {
                sent.clone()
            } else {
                format!("{} {}", buf, sent)
            };
            if !buf.is_empty() && self.tokenizer.encode(&cand).len() > CHUNK_TOKENS {
                chunks.push(buf);
                buf = sent;
            } else {
                buf = cand;
            }
        }
        if !buf.is_empty() {
            chunks.push(buf);
        }
        chunks
    }

    pub fn synthesize_with_codes(&mut self, text: &str, ref_codes: &[Vec<i32>]) -> Result<Vec<i16>, String> {
        let chunks = self.split_chunks(text);
        let mut all_pcm = Vec::new();

        for (ci, chunk) in chunks.iter().enumerate() {
            if ci > 0 {
                let sil_secs = if chunk.split_whitespace().count() <= 4 { 0.40 } else { 0.24 };
                let sil_samples = (sil_secs * (TTS_SAMPLE_RATE as f64) * 2.0) as usize;
                all_pcm.resize(all_pcm.len() + sil_samples, 0i16);
            }

            let mut rows: Vec<[i32; ROW_WIDTH]> = Vec::new();
            for &id in &self.templates.user_prompt_prefix_token_ids {
                rows.push(make_row(id, None));
            }
            rows.push(make_row(AUDIO_START_TOKEN_ID, None));
            for c in ref_codes {
                rows.push(make_row(AUDIO_USER_SLOT_TOKEN_ID, Some(c)));
            }
            rows.push(make_row(AUDIO_END_TOKEN_ID, None));
            for &id in &self.templates.user_prompt_after_reference_token_ids {
                rows.push(make_row(id, None));
            }
            for id in self.tokenizer.encode(chunk) {
                rows.push(make_row(id, None));
            }
            for &id in &self.templates.assistant_prompt_prefix_token_ids {
                rows.push(make_row(id, None));
            }
            rows.push(make_row(AUDIO_START_TOKEN_ID, None));

            let seq = rows.len();
            let flat_ids: Vec<i32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
            let input_ids = Array3::from_shape_vec((1, seq, ROW_WIDTH), flat_ids).map_err(|e| e.to_string())?;
            let attn_mask = Array2::<i32>::ones((1, seq));

            let prefill_out = self
                .prefill
                .run(ort::inputs![
                    "input_ids" => Tensor::from_array(input_ids).map_err(|e| e.to_string())?,
                    "attention_mask" => Tensor::from_array(attn_mask).map_err(|e| e.to_string())?
                ])
                .map_err(|e| format!("TTS prefill failed: {}", e))?;

            let (_, hidden_slice) = prefill_out["global_hidden"]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let mut global_hidden = hidden_slice[(seq - 1) * 768..seq * 768].to_vec();

            let mut past_keys: Vec<Array4<f32>> = Vec::with_capacity(GLOBAL_LAYERS);
            let mut past_vals: Vec<Array4<f32>> = Vec::with_capacity(GLOBAL_LAYERS);
            for l in 0..GLOBAL_LAYERS {
                let (ks, kdata) = prefill_out[format!("present_key_{}", l)]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                past_keys.push(
                    Array4::from_shape_vec(
                        (ks[0] as usize, ks[1] as usize, ks[2] as usize, ks[3] as usize),
                        kdata.to_vec(),
                    )
                    .map_err(|e| e.to_string())?,
                );
                let (vs, vdata) = prefill_out[format!("present_value_{}", l)]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                past_vals.push(
                    Array4::from_shape_vec(
                        (vs[0] as usize, vs[1] as usize, vs[2] as usize, vs[3] as usize),
                        vdata.to_vec(),
                    )
                    .map_err(|e| e.to_string())?,
                );
            }

            let mut valid_len = seq as i32;
            let mut seen = Array3::<i32>::zeros((1, N_VQ, 1024));
            let mut generated_codes: Vec<[i32; N_VQ]> = Vec::new();
            let mut rng = rand::thread_rng();

            for _ in 0..MAX_NEW_FRAMES {
                let gh = Array2::from_shape_vec((1, 768), global_hidden.clone()).map_err(|e| e.to_string())?;
                let asst_u = Array1::from_vec(vec![rng.gen::<f32>()]);
                let audio_u_vec: Vec<f32> = (0..N_VQ).map(|_| rng.gen::<f32>()).collect();
                let audio_u = Array2::from_shape_vec((1, N_VQ), audio_u_vec).map_err(|e| e.to_string())?;

                let samp_out = self
                    .sampler
                    .run(ort::inputs![
                        "global_hidden" => Tensor::from_array(gh).map_err(|e| e.to_string())?,
                        "repetition_seen_mask" => Tensor::from_array(seen.clone()).map_err(|e| e.to_string())?,
                        "assistant_random_u" => Tensor::from_array(asst_u).map_err(|e| e.to_string())?,
                        "audio_random_u" => Tensor::from_array(audio_u).map_err(|e| e.to_string())?
                    ])
                    .map_err(|e| format!("TTS sampler failed: {}", e))?;

                let should_continue = if let Ok((_, c)) = samp_out["should_continue"].try_extract_tensor::<bool>() {
                    c.first().copied().unwrap_or(false)
                } else if let Ok((_, c)) = samp_out["should_continue"].try_extract_tensor::<i32>() {
                    c.first().copied().unwrap_or(0) != 0
                } else if let Ok((_, c)) = samp_out["should_continue"].try_extract_tensor::<i64>() {
                    c.first().copied().unwrap_or(0) != 0
                } else {
                    return Err("Unexpected dtype for should_continue tensor".to_string());
                };
                if !should_continue {
                    break;
                }

                let (_, frame_ids) = samp_out["frame_token_ids"]
                    .try_extract_tensor::<i32>()
                    .map_err(|e| e.to_string())?;
                let mut codes = [0i32; N_VQ];
                for cb in 0..N_VQ {
                    codes[cb] = frame_ids[cb];
                    if (codes[cb] as usize) < 1024 {
                        seen[[0, cb, codes[cb] as usize]] = 1;
                    }
                }
                generated_codes.push(codes);

                let step_row = make_row(AUDIO_ASSISTANT_SLOT_TOKEN_ID, Some(&codes));
                let step_input = Array3::from_shape_vec((1, 1, ROW_WIDTH), step_row.to_vec())
                    .map_err(|e| e.to_string())?;
                let valid_arr = Array1::from_vec(vec![valid_len]);

                let mut inputs: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                    Vec::with_capacity(2 + GLOBAL_LAYERS * 2);
                inputs.push(("input_ids".into(), Tensor::from_array(step_input).map_err(|e| e.to_string())?.into()));
                inputs.push(("past_valid_lengths".into(), Tensor::from_array(valid_arr).map_err(|e| e.to_string())?.into()));
                for l in 0..GLOBAL_LAYERS {
                    inputs.push((
                        format!("past_key_{}", l).into(),
                        Tensor::from_array(past_keys[l].clone()).map_err(|e| e.to_string())?.into(),
                    ));
                    inputs.push((
                        format!("past_value_{}", l).into(),
                        Tensor::from_array(past_vals[l].clone()).map_err(|e| e.to_string())?.into(),
                    ));
                }

                let step_out = self
                    .decode_step
                    .run(inputs)
                    .map_err(|e| format!("TTS decode_step failed: {}", e))?;

                let (_, next_gh) = step_out["global_hidden"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                global_hidden = next_gh.to_vec();

                for l in 0..GLOBAL_LAYERS {
                    let (ks, kdata) = step_out[format!("present_key_{}", l)]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| e.to_string())?;
                    past_keys[l] = Array4::from_shape_vec(
                        (ks[0] as usize, ks[1] as usize, ks[2] as usize, ks[3] as usize),
                        kdata.to_vec(),
                    )
                    .map_err(|e| e.to_string())?;
                    let (vs, vdata) = step_out[format!("present_value_{}", l)]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| e.to_string())?;
                    past_vals[l] = Array4::from_shape_vec(
                        (vs[0] as usize, vs[1] as usize, vs[2] as usize, vs[3] as usize),
                        vdata.to_vec(),
                    )
                    .map_err(|e| e.to_string())?;
                }
                valid_len += 1;
            }

            if generated_codes.is_empty() {
                continue;
            }

            let frames = generated_codes.len();
            let flat_codes: Vec<i32> = generated_codes.iter().flat_map(|c| c.iter().copied()).collect();
            let codes_arr = Array3::from_shape_vec((1, frames, N_VQ), flat_codes).map_err(|e| e.to_string())?;
            let len_arr = Array1::from_vec(vec![frames as i32]);

            let dec_out = self
                .decode_full
                .run(ort::inputs![
                    "audio_codes" => Tensor::from_array(codes_arr).map_err(|e| e.to_string())?,
                    "audio_code_lengths" => Tensor::from_array(len_arr).map_err(|e| e.to_string())?
                ])
                .map_err(|e| format!("TTS decode_full failed: {}", e))?;

            let (ashape, adata) = dec_out["audio"]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let (_, alen) = dec_out["audio_lengths"]
                .try_extract_tensor::<i32>()
                .map_err(|e| e.to_string())?;
            let total_samples = alen.first().copied().unwrap_or(ashape[2] as i32) as usize;
            let stride = ashape[2] as usize;

            for i in 0..total_samples {
                let l = (adata[i].clamp(-1.0, 1.0) * 32767.0) as i16;
                let r = (adata[stride + i].clamp(-1.0, 1.0) * 32767.0) as i16;
                all_pcm.push(l);
                all_pcm.push(r);
            }
        }

        Ok(all_pcm)
    }

    pub fn synthesize(&mut self, text: &str, voice_id: &str) -> Result<Vec<i16>, String> {
        let (_, ref_codes) = self
            .voices
            .get(voice_id)
            .ok_or_else(|| format!("Unknown voice: {}", voice_id))?;
        let codes = ref_codes.clone();
        self.synthesize_with_codes(text, &codes)
    }
}

pub fn encode_wav_stereo_48k(pcm_i16: &[i16]) -> Result<Vec<u8>, String> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: TTS_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).map_err(|e| e.to_string())?;
        for &s in pcm_i16 {
            writer.write_sample(s).map_err(|e| e.to_string())?;
        }
        writer.finalize().map_err(|e| e.to_string())?;
    }
    Ok(cursor.into_inner())
}

pub fn delete_custom_voice_file(voices_dir: &Path, id: &str) -> Result<(), String> {
    let file_path = voices_dir.join(format!("{}.json", id));
    if file_path.exists() {
        std::fs::remove_file(&file_path).map_err(|e| format!("Failed to delete voice file: {}", e))?;
    }
    Ok(())
}

pub fn decode_audio_to_stereo_48k(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.is_empty() {
        return Err("Audio data is empty".to_string());
    }
    if let Ok(mut reader) = hound::WavReader::new(std::io::Cursor::new(bytes)) {
        let spec = reader.spec();
        let ch = spec.channels as usize;
        let samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Int => {
                let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
                reader
                    .samples::<i32>()
                    .filter_map(Result::ok)
                    .map(|s| s as f32 / max)
                    .collect()
            }
            hound::SampleFormat::Float => reader.samples::<f32>().filter_map(Result::ok).collect(),
        };
        let frames = samples.len() / ch.max(1);
        let mut stereo = Vec::with_capacity(frames * 2);
        for f in 0..frames {
            let l = samples[f * ch];
            let r = if ch > 1 { samples[f * ch + 1] } else { l };
            stereo.push(l);
            stereo.push(r);
        }
        if spec.sample_rate == TTS_SAMPLE_RATE {
            return Ok(stereo);
        }
        let out_frames = ((frames as f64) * (TTS_SAMPLE_RATE as f64) / (spec.sample_rate as f64)).round() as usize;
        let mut resampled = Vec::with_capacity(out_frames * 2);
        for i in 0..out_frames {
            let src_pos = (i as f64) * (spec.sample_rate as f64) / (TTS_SAMPLE_RATE as f64);
            let idx = (src_pos.floor() as usize).min(frames.saturating_sub(1));
            let frac = (src_pos - idx as f64) as f32;
            let next = (idx + 1).min(frames.saturating_sub(1));
            let l = stereo[idx * 2] * (1.0 - frac) + stereo[next * 2] * frac;
            let r = stereo[idx * 2 + 1] * (1.0 - frac) + stereo[next * 2 + 1] * frac;
            resampled.push(l);
            resampled.push(r);
        }
        return Ok(resampled);
    }

    // Fallback to ffmpeg for MP3/M4A/WebM/MP4/etc.
    let tmp_path = std::env::temp_dir().join(format!(
        "locavatar_clone_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::write(&tmp_path, bytes).map_err(|e| format!("Failed to write temp audio: {}", e))?;
    let ffmpeg_bin = std::env::var_os("FFMPEG_PATH")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            std::env::current_exe().ok().and_then(|exe| {
                let dir = exe.parent()?;
                let exe_name = if cfg!(target_os = "windows") { "ffmpeg.exe" } else { "ffmpeg" };
                for rel in [
                    dir.join("resources").join("win-amd").join(exe_name),
                    dir.join("resources").join("win-nvidia").join(exe_name),
                    dir.join(exe_name),
                ] {
                    if rel.is_file() {
                        return Some(rel);
                    }
                }
                None
            })
        })
        .or_else(|| {
            #[cfg(target_os = "windows")]
            {
                let p = PathBuf::from(r"C:\ffmpeg\bin\ffmpeg.exe");
                if p.is_file() {
                    return Some(p);
                }
            }
            None
        })
        .unwrap_or_else(|| {
            #[cfg(target_os = "macos")]
            {
                for cand in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
                    if Path::new(cand).is_file() {
                        return PathBuf::from(cand);
                    }
                }
            }
            PathBuf::from("ffmpeg")
        });
    let mut cmd = std::process::Command::new(ffmpeg_bin);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        tmp_path.to_string_lossy().as_ref(),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-t",
        "15",
        "-f",
        "f32le",
        "pipe:1",
    ]);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let output = cmd.output();
    let _ = std::fs::remove_file(&tmp_path);
    match output {
        Ok(out) if out.status.success() => {
            let raw = out.stdout;
            let sample_count = (raw.len() / 4) & !1; // even count for stereo
            if sample_count < 2 {
                return Err("Decoded audio has no samples".to_string());
            }
            let mut stereo = Vec::with_capacity(sample_count);
            for chunk in raw[..sample_count * 4].chunks_exact(4) {
                stereo.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(stereo)
        }
        Ok(out) => {
            let detail = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(format!("Audio decode failed (ffmpeg): {}", detail))
        }
        Err(_) => Err("Unsupported audio format (WAV required or install ffmpeg).".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore]
    fn test_moss_voice_cloning_e2e() {
        let moss_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("models")
            .join("avatar-mini-int4")
            .join("tts")
            .join("moss-tts-nano-onnx");
        assert!(moss_dir.exists(), "MOSS dir not found: {}", moss_dir.display());

        let tmp_voices = std::env::temp_dir().join("locavatar_test_voices");
        let _ = std::fs::remove_dir_all(&tmp_voices);
        std::fs::create_dir_all(&tmp_voices).unwrap();

        let (fast_voices, fast_def) = MossTts::list_voices_fast(&moss_dir, &tmp_voices).unwrap();
        println!("Fast voice list: {} voices, default={}", fast_voices.len(), fast_def);
        assert!(fast_voices.len() >= 10);
        for v in &fast_voices {
            println!("  - {} | {} | group={:?} gender={:?} lang={:?}", v.id, v.label, v.group, v.gender, v.language);
        }

        let t0 = Instant::now();
        let mut engine = MossTts::load(&moss_dir, &tmp_voices).expect("Failed to load MOSS-TTS-Nano");
        println!("Loaded MOSS-TTS-Nano ONNX in {:.2}s", t0.elapsed().as_secs_f64());

        // Step 1: Synthesize a reference WAV using built-in voice Junhao
        let t1 = Instant::now();
        let ref_pcm = engine
            .synthesize("你好，这是一段用于测试本地声音克隆功能的参考语音。", "Junhao")
            .expect("Built-in synthesis failed");
        let ref_wav = encode_wav_stereo_48k(&ref_pcm).expect("Encode ref WAV failed");
        let ref_sec = (ref_pcm.len() / 2) as f64 / (TTS_SAMPLE_RATE as f64);
        println!(
            "Synthesized reference audio: {:.2}s ({} bytes WAV) in {:.2}s",
            ref_sec,
            ref_wav.len(),
            t1.elapsed().as_secs_f64()
        );
        assert!(ref_sec >= 1.0, "Reference audio too short: {:.2}s", ref_sec);

        // Step 2: Decode WAV -> RVQ encode reference
        let t2 = Instant::now();
        let stereo = decode_audio_to_stereo_48k(&ref_wav).expect("Decode WAV failed");
        let codes = engine.encode_reference(&stereo).expect("RVQ encode_reference failed");
        println!(
            "Encoded reference into {} RVQ frames in {:.2}s",
            codes.len(),
            t2.elapsed().as_secs_f64()
        );
        assert!(!codes.is_empty());

        // Step 3: Preview synthesis with cloned RVQ codes
        let t3 = Instant::now();
        let cloned_pcm = engine
            .synthesize_with_codes("声音克隆测试成功，欢迎使用本地数字人。", &codes)
            .expect("Cloned voice synthesis failed");
        let cloned_wav = encode_wav_stereo_48k(&cloned_pcm).expect("Encode cloned WAV failed");
        let cloned_sec = (cloned_pcm.len() / 2) as f64 / (TTS_SAMPLE_RATE as f64);
        println!(
            "Synthesized cloned audio: {:.2}s ({} bytes WAV) in {:.2}s",
            cloned_sec,
            cloned_wav.len(),
            t3.elapsed().as_secs_f64()
        );
        assert!(cloned_sec >= 0.5);

        // Step 4: Save custom voice & reload via fast list
        let saved = engine
            .save_custom_voice("custom_test_voice".to_string(), "测试克隆音色".to_string(), codes)
            .expect("Save custom voice failed");
        assert!(saved.cloned);
        let (reloaded, _) = MossTts::list_voices_fast(&moss_dir, &tmp_voices).unwrap();
        assert!(reloaded.iter().any(|v| v.id == "custom_test_voice"));

        // Cleanup
        engine.delete_custom_voice("custom_test_voice").unwrap();
        let _ = std::fs::remove_dir_all(&tmp_voices);
    }
}
