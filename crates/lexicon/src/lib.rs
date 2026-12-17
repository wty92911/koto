//! # koto-lexicon
//!
//! Koto's offline base vocabulary:
//!
//! * [`ZhLexicon`] — ~300k Simplified Chinese words and characters with toneless Pinyin keys and
//!   unigram costs, compiled at build time from `data/zh_base.tsv.gz` into a compact binary that
//!   is embedded in the executable and read in place (no startup parsing).
//! * [`EnLexicon`] — a curated English / developer vocabulary with canonical casing
//!   (`GitHub`, `macOS`, `K8s`, `PR`, `Apple Silicon`, …).
//! * [`builder`] — regenerates `zh_base.tsv.gz` from the permissive upstream sources (see `NOTICE`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod builder;
pub mod en;
pub mod zh;

pub use en::{EnEntry, EnLexicon, key_of};
pub use zh::{ZhEntry, ZhLexicon};
