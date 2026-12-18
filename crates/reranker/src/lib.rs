//! # koto-reranker
//!
//! A deliberately narrow plug-in point for neural decoding and reranking.
//!
//! * [`NoopReranker`] (default): zero model download, zero latency — the deterministic lattice and
//!   the personal profile decide alone.
//! * `CandleReranker` (`--features neural-candle`): loads a standard quantized Qwen2 GGUF
//!   (e.g. `Qwen2.5-0.5B` Q4_K_M) with HuggingFace `candle` — pure Rust, Metal on macOS via
//!   candle's stock kernels, **no hand-written shaders** — supporting both Top-K reranking and
//!   syllable-synchronous Pinyin-constrained neural beam search.

#![warn(missing_docs)]

pub use koto_decoder::{Candidate, DecodeContext, DecoderConfig, Personalizer};

#[cfg(feature = "neural-candle")]
mod beam_search;
#[cfg(feature = "neural-candle")]
mod candle_backend;
#[cfg(feature = "neural-candle")]
mod pinyin_index;
#[cfg(feature = "neural-candle")]
mod qwen2_beam;

#[cfg(feature = "neural-candle")]
pub use candle_backend::CandleReranker;

/// Scores candidates or performs full Pinyin-constrained neural beam search.
pub trait NeuralReranker: Send + Sync {
    /// Short identifier for logs and benchmarks.
    fn name(&self) -> &str;

    /// Returns one score per candidate (same order, higher is better).
    fn rerank(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32>;

    /// Optional full Pinyin-constrained neural beam search directly over raw keystrokes.
    ///
    /// Returning `Some(cands)` replaces the Stage-1 whole-sentence candidates with neural beam
    /// candidates while preserving Stage-1 partial/word candidates below them.
    /// Optional full Pinyin-constrained neural beam search directly over raw keystrokes.
    ///
    /// Returning `Some(cands)` replaces the Stage-1 whole-sentence candidates with neural beam
    /// candidates while preserving Stage-1 partial/word candidates below them.
    fn decode_neural(
        &self,
        _input: &str,
        _ctx: &DecodeContext,
        _config: &DecoderConfig,
        _personal: &dyn Personalizer,
    ) -> Option<Vec<Candidate>> {
        None
    }

    /// Signals any in-flight neural decode to abort cooperatively (e.g. when a newer keystroke
    /// arrives on the UI thread).
    fn cancel_inflight(&self) {}
}

/// The default reranker: changes nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopReranker;

impl NeuralReranker for NoopReranker {
    fn name(&self) -> &str {
        "noop"
    }

    fn rerank(&self, _left_context: &str, candidates: &[Candidate]) -> Vec<f32> {
        vec![0.0; candidates.len()]
    }
}

/// Re-orders the first `top_k` whole-input candidates by `cost - weight · score` (scores are
/// shifted so the best is 0). Word candidates and the rest of the list keep their order.
pub fn apply_reranker(
    reranker: &dyn NeuralReranker,
    left_context: &str,
    candidates: &mut [Candidate],
    top_k: usize,
    weight: f32,
) {
    let k = candidates
        .iter()
        .take(top_k)
        .take_while(|c| c.sentence && c.cost.is_finite())
        .count();
    if k < 2 {
        return;
    }
    let scores = reranker.rerank(left_context, &candidates[..k]);
    if scores.len() != k || scores.iter().all(|s| *s == 0.0) {
        return;
    }
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for (c, s) in candidates[..k].iter_mut().zip(scores) {
        c.cost -= weight * (s - best);
    }
    candidates[..k].sort_by(|a, b| a.cost.total_cmp(&b.cost));
}

#[cfg(test)]
mod tests {
    use super::*;
    use koto_decoder::{DecodeContext, Decoder, NoPersonalizer};

    struct PreferLast;
    impl NeuralReranker for PreferLast {
        fn name(&self) -> &str {
            "prefer-last"
        }
        fn rerank(&self, _: &str, c: &[Candidate]) -> Vec<f32> {
            (0..c.len()).map(|i| i as f32 * 100.0).collect()
        }
    }

    #[test]
    fn noop_keeps_order_and_custom_reorders() {
        let dec = Decoder::default();
        let mut cands = dec.decode("shishi", &DecodeContext::default(), &NoPersonalizer);
        let before: Vec<String> = cands.iter().map(|c| c.text.clone()).collect();
        apply_reranker(&NoopReranker, "", &mut cands, 3, 1.0);
        let after: Vec<String> = cands.iter().map(|c| c.text.clone()).collect();
        assert_eq!(before, after);

        let mut cands = dec.decode("wofaleyigepr", &DecodeContext::default(), &NoPersonalizer);
        let k = cands
            .iter()
            .take(3)
            .take_while(|c| c.sentence && c.cost.is_finite())
            .count();
        if k >= 2 {
            let last = cands[k - 1].text.clone();
            apply_reranker(&PreferLast, "", &mut cands, 3, 1.0);
            assert_eq!(cands[0].text, last);
        }
    }
}
