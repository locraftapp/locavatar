use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::value::Tensor;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

const SAMPLE_RATE: f32 = 16000.0;
const FRAME_LEN: usize = 400;
const FRAME_SHIFT: usize = 160;
const N_FFT: usize = 512;
const N_MELS: usize = 80;
const LFR_M: usize = 7;
const LFR_N: usize = 6;
const QUERY_TOKENS: usize = 4;
const BLANK_ID: usize = 0;

pub struct SenseVoiceAsr {
    session: Session,
    tokens: HashMap<usize, String>,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    povey_window: Vec<f32>,
    mel_fb: Vec<Vec<f32>>, // [80][257]
    lang_auto: i32,
    lang_zh: i32,
    lang_en: i32,
    with_itn: i32,
}

fn build_povey_window() -> Vec<f32> {
    // (hanning(402)[1:-1] ** 0.85)
    let n = FRAME_LEN + 2;
    let mut win = Vec::with_capacity(FRAME_LEN);
    for i in 1..=FRAME_LEN {
        let h = 0.5 * (1.0 - (2.0 * PI * (i as f32) / ((n - 1) as f32)).cos());
        win.push(h.max(0.0).powf(0.85));
    }
    win
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn build_kaldi_mel_fb() -> Vec<Vec<f32>> {
    let n_bins = N_FFT / 2 + 1; // 257
    let low_mel = hz_to_mel(20.0);
    let high_mel = hz_to_mel(8000.0);
    let mut mel_points = Vec::with_capacity(N_MELS + 2);
    for i in 0..(N_MELS + 2) {
        let m = low_mel + (high_mel - low_mel) * (i as f32) / ((N_MELS + 1) as f32);
        mel_points.push(mel_to_hz(m));
    }

    let mut fb = vec![vec![0.0f32; n_bins]; N_MELS];
    for m in 0..N_MELS {
        let left = mel_points[m];
        let center = mel_points[m + 1];
        let right = mel_points[m + 2];
        for k in 0..n_bins {
            let f = (k as f32) * SAMPLE_RATE / (N_FFT as f32);
            let up = (f - left) / (center - left).max(1e-6);
            let down = (right - f) / (right - center).max(1e-6);
            fb[m][k] = up.min(down).max(0.0);
        }
    }
    fb
}

fn parse_csv_floats(s: &str) -> Vec<f32> {
    s.split(',')
        .filter_map(|v| v.trim().parse::<f32>().ok())
        .collect()
}

impl SenseVoiceAsr {
    pub fn load(asr_dir: &Path) -> Result<Self, String> {
        let int8_path = asr_dir.join("model.int8.onnx");
        let model_path = if int8_path.exists() {
            int8_path
        } else {
            asr_dir.join("model.onnx")
        };

        let session = Session::builder()
            .map_err(|e| e.to_string())?
            .with_intra_threads(2)
            .map_err(|e| e.to_string())?
            .commit_from_file(&model_path)
            .map_err(|e| format!("Failed to load SenseVoice ONNX: {}", e))?;

        let meta = session.metadata().map_err(|e| e.to_string())?;
        let neg_mean_str = meta.custom("neg_mean").map_err(|e| e.to_string())?.unwrap_or_default();
        let inv_stddev_str = meta.custom("inv_stddev").map_err(|e| e.to_string())?.unwrap_or_default();

        let neg_mean = parse_csv_floats(&neg_mean_str);
        let inv_stddev = parse_csv_floats(&inv_stddev_str);
        if neg_mean.len() != 560 || inv_stddev.len() != 560 {
            return Err(format!(
                "Invalid SenseVoice CMVN metadata sizes: {} / {}",
                neg_mean.len(),
                inv_stddev.len()
            ));
        }

        let parse_meta_i32 = |key: &str, default: i32| -> i32 {
            meta.custom(key)
                .ok()
                .flatten()
                .and_then(|v| v.trim().parse::<i32>().ok())
                .unwrap_or(default)
        };

        let tokens_text = std::fs::read_to_string(asr_dir.join("tokens.txt"))
            .map_err(|e| format!("Read tokens.txt failed: {}", e))?;
        let mut tokens = HashMap::new();
        for line in tokens_text.lines() {
            if let Some(pos) = line.rfind(' ') {
                let tok = line[..pos].to_string();
                if let Ok(id) = line[pos + 1..].trim().parse::<usize>() {
                    tokens.insert(id, tok);
                }
            }
        }

        let lang_auto = parse_meta_i32("lang_auto", 0);
        let lang_zh = parse_meta_i32("lang_zh", 3);
        let lang_en = parse_meta_i32("lang_en", 4);
        let with_itn = parse_meta_i32("with_itn", 14);
        let _ = parse_meta_i32;
        drop(meta);

        Ok(Self {
            session,
            tokens,
            neg_mean,
            inv_stddev,
            povey_window: build_povey_window(),
            mel_fb: build_kaldi_mel_fb(),
            lang_auto,
            lang_zh,
            lang_en,
            with_itn,
        })
    }

    fn extract_features(&self, pcm_i16: &[i16]) -> Array3<f32> {
        if pcm_i16.len() < FRAME_LEN {
            return Array3::<f32>::zeros((1, 0, 560));
        }

        let n_frames = 1 + (pcm_i16.len() - FRAME_LEN) / FRAME_SHIFT;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let n_bins = N_FFT / 2 + 1;

        let mut fbank = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let start = f * FRAME_SHIFT;
            let slice = &pcm_i16[start..start + FRAME_LEN];
            let mean = slice.iter().map(|&s| s as f32).sum::<f32>() / (FRAME_LEN as f32);

            let mut frame = vec![0.0f32; FRAME_LEN];
            for i in 0..FRAME_LEN {
                frame[i] = (slice[i] as f32) - mean;
            }
            for i in (1..FRAME_LEN).rev() {
                frame[i] -= 0.97 * frame[i - 1];
            }
            frame[0] *= 0.03;

            let mut fft_buf = vec![Complex::new(0.0f32, 0.0f32); N_FFT];
            for i in 0..FRAME_LEN {
                fft_buf[i].re = frame[i] * self.povey_window[i];
            }
            fft.process(&mut fft_buf);

            let mut power = vec![0.0f32; n_bins];
            for k in 0..n_bins {
                power[k] = fft_buf[k].re * fft_buf[k].re + fft_buf[k].im * fft_buf[k].im;
            }

            let mut mel = vec![0.0f32; N_MELS];
            for m in 0..N_MELS {
                let mut sum = 0.0f32;
                let row = &self.mel_fb[m];
                for k in 0..n_bins {
                    sum += power[k] * row[k];
                }
                mel[m] = sum.max(f32::EPSILON).ln();
            }
            fbank.push(mel);
        }

        // LFR (m=7, n=6) + CMVN
        let t_lfr = (n_frames + LFR_N - 1) / LFR_N;
        let left_pad = (LFR_M - 1) / 2; // 3
        let mut padded = Vec::with_capacity(left_pad + n_frames + LFR_M);
        for _ in 0..left_pad {
            padded.push(fbank[0].clone());
        }
        padded.extend(fbank);
        let last = padded.last().unwrap().clone();
        while padded.len() < t_lfr * LFR_N + LFR_M {
            padded.push(last.clone());
        }

        let mut out = Array3::<f32>::zeros((1, t_lfr, 560));
        for i in 0..t_lfr {
            let base = i * LFR_N;
            for j in 0..LFR_M {
                let frame_feat = &padded[base + j];
                for k in 0..N_MELS {
                    let col = j * N_MELS + k;
                    out[[0, i, col]] = (frame_feat[k] + self.neg_mean[col]) * self.inv_stddev[col];
                }
            }
        }
        out
    }

    pub fn transcribe(&mut self, pcm_i16: &[i16], language: &str) -> Result<String, String> {
        let feats = self.extract_features(pcm_i16);
        let t_lfr = feats.shape()[1];
        if t_lfr == 0 {
            return Ok(String::new());
        }

        let lang_id = match language {
            "zh" => self.lang_zh,
            "en" => self.lang_en,
            _ => self.lang_auto,
        };

        let x_val = Tensor::from_array(feats).map_err(|e| e.to_string())?;
        let len_val = Tensor::from_array(Array1::from_vec(vec![t_lfr as i32])).map_err(|e| e.to_string())?;
        let lang_val = Tensor::from_array(Array1::from_vec(vec![lang_id])).map_err(|e| e.to_string())?;
        let itn_val = Tensor::from_array(Array1::from_vec(vec![self.with_itn])).map_err(|e| e.to_string())?;

        let outputs = self
            .session
            .run(ort::inputs![
                "x" => x_val,
                "x_length" => len_val,
                "language" => lang_val,
                "text_norm" => itn_val
            ])
            .map_err(|e| format!("SenseVoice run failed: {}", e))?;

        let (shape, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if shape.len() != 3 {
            return Ok(String::new());
        }
        let t_out = shape[1] as usize;
        let vocab_size = shape[2] as usize;

        let mut text = String::new();
        let mut prev = usize::MAX;
        for t in QUERY_TOKENS..t_out {
            let row_start = t * vocab_size;
            let row = &logits[row_start..row_start + vocab_size];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = idx;
                }
            }
            if best_id != prev && best_id != BLANK_ID {
                if let Some(tok) = self.tokens.get(&best_id) {
                    if !(tok.starts_with("<|") && tok.ends_with("|>")) {
                        text.push_str(tok);
                    }
                }
            }
            prev = best_id;
        }

        Ok(text.replace('\u{2581}', " ").trim().to_string())
    }
}
