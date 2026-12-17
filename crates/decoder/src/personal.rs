//! The narrow interface through which personal data influences decoding.

/// Decoding context supplied by the host session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecodeContext {
    /// Surface of the last committed token (for bigram / correction context).
    pub left_context: Option<String>,
    /// Bundle identifier of the active host application.
    pub bundle_id: Option<String>,
}

impl DecodeContext {
    /// Context with an app bundle id.
    pub fn with_bundle(bundle_id: impl Into<String>) -> Self {
        Self {
            left_context: None,
            bundle_id: Some(bundle_id.into()),
        }
    }
}

/// Personal adjustments applied on lattice edges. All bonuses are in nats and are *subtracted*
/// from edge costs (positive = more likely). Implementations must be cheap: they are queried for
/// every lattice edge on every keystroke.
pub trait Personalizer {
    /// Surfaces the user taught for this exact typed key (learned words, corrections).
    fn phrases_for_key(&self, _key: &str, _ctx: &DecodeContext, _out: &mut Vec<String>) {}

    /// Longest key stored by [`Personalizer::phrases_for_key`].
    fn max_phrase_key_len(&self) -> usize {
        0
    }

    /// Combined unigram / app-affinity / correction bonus for a token.
    fn token_bonus(&self, _key: &str, _surface: &str, _english: bool, _ctx: &DecodeContext) -> f32 {
        0.0
    }

    /// True if some bigram ends in `surface` (lets the decoder skip bigram lookups).
    fn has_bigram_to(&self, _surface: &str) -> bool {
        false
    }

    /// Personal bigram bonus for `prev → curr`.
    fn bigram_bonus(&self, _prev: &str, _curr: &str) -> f32 {
        0.0
    }

    /// App-style bias added to every English token in this context.
    fn english_bias(&self, _ctx: &DecodeContext) -> f32 {
        0.0
    }
}

/// A personalizer that changes nothing (pure base lattice).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoPersonalizer;

impl Personalizer for NoPersonalizer {}
