use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

pub const VAD_CHUNK: usize = 512;
pub const VAD_CONTEXT: usize = 64;
pub const ASR_RATE: i64 = 16000;

pub struct SileroVad {
    session: Session,
    state: Array3<f32>,
    context: Vec<f32>,
    speech: bool,
}

impl SileroVad {
    pub fn load(model_path: &Path) -> Result<Self, String> {
        let session = Session::builder()
            .map_err(|e| e.to_string())?
            .with_intra_threads(1)
            .map_err(|e| e.to_string())?
            .commit_from_file(model_path)
            .map_err(|e| format!("Failed to load Silero VAD: {}", e))?;

        Ok(Self {
            session,
            state: Array3::<f32>::zeros((2, 1, 128)),
            context: vec![0.0f32; VAD_CONTEXT],
            speech: false,
        })
    }

    pub fn is_speech(&self) -> bool {
        self.speech
    }

    /// Process exactly 512 16kHz i16 PCM samples and return updated speech state.
    pub fn process_chunk(&mut self, pcm_i16: &[i16]) -> Result<bool, String> {
        if pcm_i16.len() != VAD_CHUNK {
            return Err(format!("Expected {} samples, got {}", VAD_CHUNK, pcm_i16.len()));
        }

        let mut buf = Vec::with_capacity(VAD_CONTEXT + VAD_CHUNK);
        buf.extend_from_slice(&self.context);
        for &s in pcm_i16 {
            buf.push(s as f32 / 32768.0);
        }

        let input = Array2::from_shape_vec((1, VAD_CONTEXT + VAD_CHUNK), buf.clone())
            .map_err(|e| e.to_string())?;
        let sr = Array1::from_vec(vec![ASR_RATE]);

        let input_val = Tensor::from_array(input).map_err(|e| e.to_string())?;
        let state_val = Tensor::from_array(self.state.clone()).map_err(|e| e.to_string())?;
        let sr_val = Tensor::from_array(sr).map_err(|e| e.to_string())?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input" => input_val,
                "state" => state_val,
                "sr" => sr_val
            ])
            .map_err(|e| format!("Silero VAD run failed: {}", e))?;

        let (_, out_slice) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let prob = out_slice.first().copied().unwrap_or(0.0);

        let (state_shape, state_slice) = outputs["stateN"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if state_shape.len() == 3 {
            self.state = Array3::from_shape_vec(
                (state_shape[0] as usize, state_shape[1] as usize, state_shape[2] as usize),
                state_slice.to_vec(),
            )
            .map_err(|e| e.to_string())?;
        }

        self.context.copy_from_slice(&buf[buf.len() - VAD_CONTEXT..]);
        let thresh = if self.speech { 0.35 } else { 0.5 };
        self.speech = prob > thresh;
        Ok(self.speech)
    }
}
