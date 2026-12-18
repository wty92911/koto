//! The shared engine: decoder + personal profile + optional reranker.

use std::sync::{Mutex, MutexGuard};

use koto_decoder::{
    Candidate, DecodeContext, Decoder, DecoderConfig, NoPersonalizer, Personalizer,
};
use koto_profile::{LearnToken, Profile};
use koto_reranker::{NeuralReranker, NoopReranker, apply_reranker};

/// Engine-wide settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineConfig {
    /// Decoder settings (scheme, fuzzy, typo, Pangu, weights).
    pub decoder: DecoderConfig,
    /// Candidates per page (1–9).
    pub page_size: usize,
    /// Insert a Pangu space between consecutive commits (`中文` then `Rust`).
    pub pangu_across_commits: bool,
    /// Learn from commits (profile writes).
    pub learn: bool,
    /// Number of whole-input candidates offered to the reranker.
    pub rerank_top_k: usize,
    /// Weight of reranker scores.
    pub rerank_weight: f32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            decoder: DecoderConfig::default(),
            page_size: 9,
            pangu_across_commits: true,
            learn: true,
            rerank_top_k: 3,
            rerank_weight: 1.0,
        }
    }
}

/// Decoder + profile + reranker, shared by all sessions.
pub struct Engine {
    decoder: Decoder,
    profile: Option<Mutex<Profile>>,
    reranker: Box<dyn NeuralReranker>,
    config: EngineConfig,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("config", &self.config)
            .field("profile", &self.profile.is_some())
            .field("reranker", &self.reranker.name())
            .finish()
    }
}

impl Engine {
    /// Creates an engine. `profile = None` disables personalization entirely.
    pub fn new(config: EngineConfig, profile: Option<Profile>) -> Self {
        Self {
            decoder: Decoder::new(config.decoder),
            profile: profile.map(Mutex::new),
            reranker: Box::new(NoopReranker),
            config,
        }
    }

    /// Replaces the reranker.
    pub fn with_reranker(mut self, reranker: Box<dyn NeuralReranker>) -> Self {
        self.reranker = reranker;
        self
    }

    /// Settings.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// The decoder.
    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// Reranker name.
    pub fn reranker_name(&self) -> &str {
        self.reranker.name()
    }

    /// Locks the profile (if any).
    pub fn profile(&self) -> Option<MutexGuard<'_, Profile>> {
        self.profile
            .as_ref()
            .map(|m| m.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// Decodes `input` with personalization and optional neural beam decoding / reranking.
    pub fn decode(&self, input: &str, ctx: &DecodeContext) -> Vec<Candidate> {
        let mut cands = match self.profile() {
            Some(p) => self.decoder.decode(input, ctx, &*p as &dyn Personalizer),
            None => self.decoder.decode(input, ctx, &NoPersonalizer),
        };
        if self.reranker.name() != "noop" {
            let neural_sentences = match self.profile() {
                Some(p) => self.reranker.decode_neural(
                    input,
                    ctx,
                    &self.config.decoder,
                    &*p as &dyn Personalizer,
                ),
                None => {
                    self.reranker
                        .decode_neural(input, ctx, &self.config.decoder, &NoPersonalizer)
                }
            };
            if let Some(mut ns) = neural_sentences {
                // Keep neural whole-sentence candidates first, followed by Stage-1 partial/word
                // candidates (deduplicating any identical surface).
                let seen: std::collections::HashSet<String> =
                    ns.iter().map(|c| c.text.clone()).collect();
                for c in cands {
                    if !c.sentence || !seen.contains(&c.text) {
                        ns.push(c);
                    }
                }
                return ns;
            }
            apply_reranker(
                self.reranker.as_ref(),
                ctx.left_context.as_deref().unwrap_or(""),
                &mut cands,
                self.config.rerank_top_k,
                self.config.rerank_weight,
            );
        }
        cands
    }

    /// Learns a commit (no-op without a profile or with learning disabled).
    pub fn learn_commit(&self, tokens: &[LearnToken], ctx: &DecodeContext) {
        if !self.config.learn {
            return;
        }
        if let Some(mut p) = self.profile() {
            let _ = p.learn_commit(
                tokens,
                ctx.left_context.as_deref(),
                ctx.bundle_id.as_deref(),
            );
        }
    }

    /// Learns a correction.
    pub fn learn_correction(&self, key: &str, ctx: &DecodeContext, surface: &str, rejected: &str) {
        if !self.config.learn {
            return;
        }
        if let Some(mut p) = self.profile() {
            let _ = p.learn_correction(
                key,
                ctx.left_context.as_deref(),
                ctx.bundle_id.as_deref(),
                surface,
                rejected,
            );
        }
    }
}
