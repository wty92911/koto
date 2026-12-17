//! # koto-phonetics
//!
//! Deterministic Pinyin phonetics for Koto: the syllable inventory, Full Pinyin segmentation with
//! Jianpin abbreviations, Shuangpin (Xiaohe / Ziranma / Microsoft), configurable fuzzy phonology
//! and bounded QWERTY typo tolerance. Everything here is pure, allocation-light and offline.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod fuzzy;
pub mod graph;
pub mod shuangpin;
pub mod syllable;
pub mod typo;

pub use fuzzy::FuzzyConfig;
pub use graph::{
    GraphOptions, PhoneticPenalties, Scheme, Slot, SlotKind, SylChoice, SyllableGraph, build_graph,
};
pub use shuangpin::ShuangpinScheme;
pub use syllable::{
    INITIALS, MAX_SYLLABLE_LEN, SYLLABLES, SylId, initial_of, min_full_syllables, split_syllable,
    strip_tones, syllable_count, syllable_id, syllable_text,
};
