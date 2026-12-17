//! # koto-core
//!
//! The IME brain shared by the CLI and the macOS host: an [`Engine`] (decoder + SQLite profile +
//! optional reranker) and a per-client [`Session`] state machine that implements
//!
//! * Left/Right `Shift` tap → inline `中` / `En` toggle (committing the composition as typed),
//! * uppercase-initial direct English (`GitHub` typed with a capital stays literal),
//! * Chinese punctuation mapping (digit-aware), candidate paging and partial selection,
//! * learning: commits feed the 4-layer profile, non-Top-1 picks and *implicit* backspace-and-
//!   retype fixes become corrections,
//! * active host `bundle_id` tracking for per-app style.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod config;
mod engine;
mod punct;
mod session;

pub use engine::{Engine, EngineConfig};
pub use koto_decoder::{Candidate, DecodeContext, DecoderConfig};
pub use koto_profile::Profile;
pub use punct::{PunctState, map_punct};
pub use session::{Key, Mode, Session, View};

#[cfg(test)]
mod tests;
