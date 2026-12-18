//! Optional GGUF Qwen2 neural beam decoder & reranker on stock HuggingFace `candle`
//! (Apple Metal on macOS, CPU elsewhere — ZERO hand-written `.metal` shaders).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use tokenizers::Tokenizer;

use crate::beam_search::{PrefixCache, decode_constrained_beam};
use crate::pinyin_index::TokenPinyinIndex;
use crate::qwen2_beam::Qwen2BeamModel;
use crate::{Candidate, DecodeContext, DecoderConfig, NeuralReranker, Personalizer};

/// Quantized Qwen2 neural engine supporting both Top-K reranking and full
/// syllable-synchronous Pinyin-constrained neural beam search with incremental KV caching
/// and cooperative keystroke preemption.
pub struct CandleReranker {
    model: Qwen2BeamModel,
    tokenizer: Tokenizer,
    index: TokenPinyinIndex,
    prefix_cache: Mutex<Option<PrefixCache>>,
    cancel_gen: AtomicU64,
    name: String,
}

impl std::fmt::Debug for CandleReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CandleReranker")
            .field("name", &self.name)
            .field("vocab_size", &self.model.vocab_size())
            .finish()
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl CandleReranker {
    /// Default local model directory: `~/Library/Application Support/Koto/models`.
    pub fn default_model_paths() -> Option<(PathBuf, PathBuf)> {
        let home = std::env::var_os("HOME")?;
        let dir = PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Koto")
            .join("models");
        let tok = dir.join("tokenizer.json");
        if !tok.is_file() {
            return None;
        }
        for name in [
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "qwen2.5-0.5b-instruct-q4_0.gguf",
            "qwen2.5-0.5b-q4_k_m.gguf",
        ] {
            let p = dir.join(name);
            if p.is_file() {
                return Some((p, tok));
            }
        }
        None
    }

    /// Loads `model.gguf` and `tokenizer.json` onto Apple Metal (or CPU fallback) and builds
    /// the Pinyin-to-Token index once.
    pub fn load(gguf: &Path, tokenizer: &Path) -> Result<Self, String> {
        let model = Qwen2BeamModel::load(gguf).map_err(err)?;
        let tokenizer = Tokenizer::from_file(tokenizer).map_err(err)?;
        let index = TokenPinyinIndex::build(&tokenizer);
        Ok(Self {
            model,
            tokenizer,
            index,
            prefix_cache: Mutex::new(None),
            cancel_gen: AtomicU64::new(0),
            name: format!(
                "candle-beam:{}",
                gguf.file_stem().and_then(|s| s.to_str()).unwrap_or("gguf")
            ),
        })
    }
}

impl NeuralReranker for CandleReranker {
    fn name(&self) -> &str {
        &self.name
    }

    fn cancel_inflight(&self) {
        self.cancel_gen.fetch_add(1, Ordering::Relaxed);
    }

    fn rerank(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32> {
        let encode = |s: &str| -> Vec<u32> {
            self.tokenizer
                .encode(s, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default()
        };
        let mut ctx_ids = vec![151_644u32, 872, 198];
        if !left_context.is_empty() {
            ctx_ids.extend(encode(left_context));
        }
        candidates
            .iter()
            .map(|c| {
                let ids = encode(&c.text);
                if ids.is_empty() {
                    return f32::NEG_INFINITY;
                }
                self.model
                    .score_sequence(&ctx_ids, &ids)
                    .unwrap_or(f32::NEG_INFINITY)
            })
            .collect()
    }

    fn decode_neural(
        &self,
        input: &str,
        ctx: &DecodeContext,
        config: &DecoderConfig,
        personal: &dyn Personalizer,
    ) -> Option<Vec<Candidate>> {
        let my_gen = self.cancel_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
        if self.cancel_gen.load(Ordering::Relaxed) != my_gen {
            return None;
        }
        match decode_constrained_beam(
            &self.model,
            &self.tokenizer,
            &self.index,
            &mut cache,
            Some((&self.cancel_gen, my_gen)),
            input,
            ctx,
            config,
            personal,
        ) {
            Ok(cands) if !cands.is_empty() => Some(cands),
            _ => None,
        }
    }
}
