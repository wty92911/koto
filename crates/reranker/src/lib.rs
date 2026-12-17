//! # koto-reranker
//!
//! A deliberately narrow plug-in point for neural reranking of the lattice's top candidates.
//!
//! * [`NoopReranker`] (default): zero model download, zero latency — the deterministic lattice and
//!   the personal profile decide alone.
//! * `CandleReranker` (`--features neural-candle`): loads a standard quantized GGUF causal LM
//!   (e.g. Qwen2.5-0.5B-Instruct Q4) with HuggingFace `candle` — pure Rust, Metal on macOS via
//!   candle's stock kernels, **no hand-written shaders** — and scores each candidate by its
//!   log-likelihood after the left context.

#![warn(missing_docs)]

pub use koto_decoder::Candidate;

#[cfg(feature = "neural-candle")]
mod candle_backend;
#[cfg(feature = "neural-candle")]
pub use candle_backend::CandleReranker;

/// Scores candidates given the text left of the cursor. Higher scores are better; scores are
/// compared only within one call (typically log-likelihoods).
pub trait NeuralReranker: Send + Sync {
    /// Short identifier for logs and benchmarks.
    fn name(&self) -> &str;
    /// Returns one score per candidate (same order).
    fn rerank(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32>;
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
