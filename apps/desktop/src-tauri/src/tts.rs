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
    pub gender: Option<String>,
    pub cloned: bool,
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
    voice: String,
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
            let info = VoiceInfo {
                id: bv.voice.clone(),
                label: bv.display_name.unwrap_or_else(|| bv.voice.clone()),
                gender: bv.group,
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
                                gender: Some("cloned".to_string()),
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
        for f in 0..frames {
            let base = f * N_VQ;
            result.push(codes_slice[base..base + N_VQ].to_vec());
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
            gender: Some("cloned".to_string()),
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

                let (_, cont) = samp_out["should_continue"]
                    .try_extract_tensor::<i32>()
                    .map_err(|e| e.to_string())?;
                if cont.first().copied().unwrap_or(0) == 0 {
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
