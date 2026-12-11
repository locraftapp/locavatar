use prost::Message;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, PartialEq, Message)]
struct ModelProto {
    #[prost(message, repeated, tag = "1")]
    pieces: Vec<SentencePiece>,
    #[prost(message, optional, tag = "2")]
    trainer_spec: Option<TrainerSpec>,
}

#[derive(Clone, PartialEq, Message)]
struct SentencePiece {
    #[prost(string, optional, tag = "1")]
    piece: Option<String>,
    #[prost(float, optional, tag = "2")]
    score: Option<f32>,
    #[prost(int32, optional, tag = "3")]
    r#type: Option<i32>,
}

#[derive(Clone, PartialEq, Message)]
struct TrainerSpec {
    #[prost(int32, optional, tag = "32")]
    unk_id: Option<i32>,
    #[prost(bool, optional, tag = "35")]
    byte_fallback: Option<bool>,
}

pub struct SentencePieceTokenizer {
    vocab: HashMap<String, (i32, f32)>,
    byte_tokens: HashMap<u8, i32>,
    unk_id: i32,
    byte_fallback: bool,
}

impl SentencePieceTokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("Read tokenizer.model failed: {}", e))?;
        let proto = ModelProto::decode(bytes.as_slice())
            .map_err(|e| format!("Decode tokenizer.model failed: {}", e))?;

        let unk_id = proto
            .trainer_spec
            .as_ref()
            .and_then(|s| s.unk_id)
            .unwrap_or(0);
        let byte_fallback = proto
            .trainer_spec
            .as_ref()
            .and_then(|s| s.byte_fallback)
            .unwrap_or(true);

        let mut vocab = HashMap::with_capacity(proto.pieces.len());
        let mut byte_tokens = HashMap::new();

        for (idx, sp) in proto.pieces.into_iter().enumerate() {
            let id = idx as i32;
            let piece = sp.piece.unwrap_or_default();
            let score = sp.score.unwrap_or(0.0);
            let ptype = sp.r#type.unwrap_or(1);

            if ptype == 6 && piece.starts_with("<0x") && piece.ends_with('>') && piece.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    byte_tokens.insert(b, id);
                }
            }
            if ptype == 1 || ptype == 4 {
                vocab.insert(piece, (id, score));
            }
        }

        Ok(Self {
            vocab,
            byte_tokens,
            unk_id,
            byte_fallback,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        // SentencePiece whitespace normalization: prefix with ▁ and replace spaces with ▁
        let normalized = format!("\u{2581}{}", trimmed.replace(' ', "\u{2581}"));
        let chars: Vec<(usize, char)> = normalized.char_indices().collect();
        let n = chars.len();
        if n == 0 {
            return Vec::new();
        }

        // Viterbi DP over character positions 0..=n
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut back_ptr: Vec<(usize, Option<i32>)> = vec![(0, None); n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            if !best_score[i].is_finite() {
                continue;
            }
            let start_byte = chars[i].0;
            let max_end = (i + 32).min(n);
            let mut matched_any = false;

            for j in (i + 1)..=max_end {
                let end_byte = if j < n { chars[j].0 } else { normalized.len() };
                let sub = &normalized[start_byte..end_byte];
                if let Some(&(id, score)) = self.vocab.get(sub) {
                    let cand = best_score[i] + (score as f64);
                    if cand > best_score[j] {
                        best_score[j] = cand;
                        back_ptr[j] = (i, Some(id));
                    }
                    matched_any = true;
                }
            }

            if !matched_any || best_score[i + 1] == f64::NEG_INFINITY {
                let penalty = -20.0;
                let cand = best_score[i] + penalty;
                if cand > best_score[i + 1] {
                    best_score[i + 1] = cand;
                    back_ptr[i + 1] = (i, None);
                }
            }
        }

        let mut segments = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let (prev, maybe_id) = back_ptr[pos];
            segments.push((prev, pos, maybe_id));
            pos = prev;
        }
        segments.reverse();

        let mut ids = Vec::new();
        for (start_ci, end_ci, maybe_id) in segments {
            if let Some(id) = maybe_id {
                ids.push(id);
            } else {
                let start_b = chars[start_ci].0;
                let end_b = if end_ci < n { chars[end_ci].0 } else { normalized.len() };
                let slice = &normalized[start_b..end_b];
                if self.byte_fallback && !self.byte_tokens.is_empty() {
                    for &b in slice.as_bytes() {
                        ids.push(*self.byte_tokens.get(&b).unwrap_or(&self.unk_id));
                    }
                } else {
                    ids.push(self.unk_id);
                }
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    #[ignore]
    fn test_tokenizer_vs_manifest() {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("models")
            .join("avatar-mini-int4")
            .join("tts")
            .join("moss-tts-nano-onnx")
            .join("MOSS-TTS-Nano-100M-ONNX")
            .join("tokenizer.model");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(&p).unwrap();
        let proto = ModelProto::decode(bytes.as_slice()).unwrap();
        println!("pieces={} trainer_spec={:?}", proto.pieces.len(), proto.trainer_spec);
        for i in 0..10 {
            println!("  piece[{}] = {:?}", i, proto.pieces[i]);
        }
        let tok = SentencePieceTokenizer::load(&p).unwrap();
        let zh = tok.encode("欢迎关注模思智能、上海创智学院与复旦大学自然语言处理实验室。");
        let en = tok.encode("OpenMOSS Team is jointly established by Shanghai Innovation Institution");
        println!("RUST ZH: {:?}", zh);
        println!("RUST EN: {:?}", en);
    }
}
