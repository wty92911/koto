//! Optional GGUF causal-LM reranker on HuggingFace `candle` (Metal on macOS, CPU elsewhere).

use std::path::Path;
use std::sync::Mutex;

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_qwen2::ModelWeights;
use tokenizers::Tokenizer;

use crate::{Candidate, NeuralReranker};

/// Scores candidates by `log P(candidate | left context)` under a quantized Qwen2-family GGUF.
pub struct CandleReranker {
    model: Mutex<ModelWeights>,
    tokenizer: Tokenizer,
    device: Device,
    name: String,
}

impl std::fmt::Debug for CandleReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CandleReranker")
            .field("name", &self.name)
            .finish()
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl CandleReranker {
    /// Loads `model.gguf` and its `tokenizer.json`. Uses Metal when available.
    pub fn load(gguf: &Path, tokenizer: &Path) -> Result<Self, String> {
        let device = Device::new_metal(0).unwrap_or(Device::Cpu);
        let mut file = std::fs::File::open(gguf).map_err(err)?;
        let content = gguf_file::Content::read(&mut file).map_err(err)?;
        let model = ModelWeights::from_gguf(content, &mut file, &device).map_err(err)?;
        let tokenizer = Tokenizer::from_file(tokenizer).map_err(err)?;
        Ok(Self {
            model: Mutex::new(model),
            tokenizer,
            device,
            name: format!(
                "candle:{}",
                gguf.file_stem().and_then(|s| s.to_str()).unwrap_or("gguf")
            ),
        })
    }

    fn score(
        &self,
        model: &mut ModelWeights,
        context: &[u32],
        cand: &[u32],
    ) -> Result<f32, String> {
        // Prefill the context (position 0 resets the KV cache), then feed candidate tokens one at
        // a time, accumulating the log-probability of each next token.
        let mut tokens: Vec<u32> = context.to_vec();
        if tokens.is_empty() {
            tokens.push(cand[0]);
        }
        let input = Tensor::new(tokens.as_slice(), &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(err)?;
        let mut logits = model.forward(&input, 0).map_err(err)?;
        let start = usize::from(context.is_empty());
        let mut total = 0.0f32;
        for (pos, &t) in (tokens.len()..).zip(cand[start..].iter()) {
            let lp = candle_nn_log_softmax(&logits).map_err(err)?;
            let v: Vec<f32> = lp.squeeze(0).and_then(|x| x.to_vec1()).map_err(err)?;
            total += v.get(t as usize).copied().unwrap_or(-30.0);
            let input = Tensor::new(&[t], &self.device)
                .and_then(|x| x.unsqueeze(0))
                .map_err(err)?;
            logits = model.forward(&input, pos).map_err(err)?;
        }
        Ok(total)
    }
}

fn candle_nn_log_softmax(logits: &Tensor) -> candle_core::Result<Tensor> {
    let logits = logits.to_dtype(candle_core::DType::F32)?;
    let max = logits.max_keepdim(candle_core::D::Minus1)?;
    let shifted = logits.broadcast_sub(&max)?;
    let lse = shifted.exp()?.sum_keepdim(candle_core::D::Minus1)?.log()?;
    shifted.broadcast_sub(&lse)
}

impl NeuralReranker for CandleReranker {
    fn name(&self) -> &str {
        &self.name
    }

    fn rerank(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32> {
        let encode = |s: &str| -> Vec<u32> {
            self.tokenizer
                .encode(s, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default()
        };
        let context = encode(left_context);
        let Ok(mut model) = self.model.lock() else {
            return vec![0.0; candidates.len()];
        };
        candidates
            .iter()
            .map(|c| {
                let ids = encode(&c.text);
                if ids.is_empty() {
                    return f32::NEG_INFINITY;
                }
                self.score(&mut model, &context, &ids)
                    .unwrap_or(f32::NEG_INFINITY)
            })
            .collect()
    }
}
