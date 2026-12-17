//! Syllable graph construction: every way the raw key string can be read as Pinyin syllables.
//!
//! The graph is a DAG over byte positions of the (lowercase ASCII) input. Each [`Slot`] spans
//! `start..end` and lists the syllables it may stand for, each with a phonetic penalty (in nats)
//! describing how far the reading is from an exact, complete syllable.

use crate::fuzzy::FuzzyConfig;
use crate::shuangpin::ShuangpinScheme;
use crate::syllable::{
    MAX_SYLLABLE_LEN, SylId, leading_initial, syllable_id, syllables_with_initial,
    syllables_with_prefix,
};
use crate::typo::{TypoKind, typo_repairs};

/// The input scheme used to read keys as syllables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scheme {
    /// Full Pinyin (with Jianpin abbreviations).
    #[default]
    Full,
    /// Two-key Shuangpin.
    Shuangpin(ShuangpinScheme),
}

impl Scheme {
    /// Parses `full`, `xiaohe`, `ziranma`, `microsoft` (and aliases).
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "full" | "quanpin" | "pinyin" => Some(Self::Full),
            other => ShuangpinScheme::parse(other).map(Self::Shuangpin),
        }
    }

    /// Stable short name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Shuangpin(s) => s.name(),
        }
    }

    /// True if `b` is a key that participates in syllables for this scheme.
    pub fn is_syllable_key(self, b: u8) -> bool {
        b.is_ascii_lowercase() || (self == Self::Shuangpin(ShuangpinScheme::Microsoft) && b == b';')
    }
}

/// How a syllable choice was derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKind {
    /// The keys spell the syllable exactly.
    Exact,
    /// Fuzzy-phonology alternative of an exact syllable.
    Fuzzy,
    /// Jianpin abbreviation: only the initial was typed.
    Abbrev,
    /// Unfinished syllable at the end of the input.
    Prefix,
    /// Bounded typo repair.
    Typo,
}

/// One syllable reading of a slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SylChoice {
    /// The syllable.
    pub syl: SylId,
    /// Phonetic penalty in nats (0 for exact).
    pub penalty: f32,
    /// Derivation.
    pub kind: SlotKind,
}

/// A span of the input that can be read as one syllable.
#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    /// Exclusive end byte position.
    pub end: usize,
    /// Possible syllables, de-duplicated, best penalty kept.
    pub choices: Vec<SylChoice>,
}

/// Penalties (nats) for non-exact syllable readings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhoneticPenalties {
    /// Fuzzy-phonology substitution.
    pub fuzzy: f32,
    /// Jianpin initial-only abbreviation (not at the end of input).
    pub abbrev: f32,
    /// Unfinished syllable at the end of the input.
    pub prefix: f32,
    /// Adjacent key transposition.
    pub typo_transposition: f32,
    /// Doubled key.
    pub typo_doubled: f32,
    /// Neighbouring key slip.
    pub typo_neighbour: f32,
}

impl Default for PhoneticPenalties {
    fn default() -> Self {
        Self {
            fuzzy: 1.5,
            abbrev: 3.0,
            prefix: 1.0,
            typo_transposition: 4.5,
            typo_doubled: 4.5,
            typo_neighbour: 6.0,
        }
    }
}

/// Options controlling which readings are generated.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GraphOptions {
    /// Input scheme.
    pub scheme: Scheme,
    /// Fuzzy pairs.
    pub fuzzy: FuzzyConfig,
    /// Enable bounded QWERTY typo tolerance.
    pub typo: bool,
    /// Penalties.
    pub penalties: PhoneticPenalties,
}

/// The syllable DAG for one input string.
#[derive(Debug, Clone, Default)]
pub struct SyllableGraph {
    /// Input length in bytes.
    pub len: usize,
    /// `slots[start]` lists slots beginning at `start`.
    pub slots: Vec<Vec<Slot>>,
}

impl SyllableGraph {
    fn add(&mut self, start: usize, end: usize, syl: SylId, penalty: f32, kind: SlotKind) {
        let slots = &mut self.slots[start];
        let slot = match slots.iter_mut().position(|s| s.end == end) {
            Some(i) => &mut slots[i],
            None => {
                slots.push(Slot {
                    end,
                    choices: Vec::new(),
                });
                slots.last_mut().expect("just pushed")
            }
        };
        if let Some(c) = slot.choices.iter_mut().find(|c| c.syl == syl) {
            if penalty < c.penalty {
                c.penalty = penalty;
                c.kind = kind;
            }
        } else {
            slot.choices.push(SylChoice { syl, penalty, kind });
        }
    }

    fn add_with_fuzzy(&mut self, start: usize, end: usize, syl: SylId, opts: &GraphOptions) {
        self.add(start, end, syl, 0.0, SlotKind::Exact);
        for alt in opts.fuzzy.alternatives(syl) {
            self.add(start, end, alt, opts.penalties.fuzzy, SlotKind::Fuzzy);
        }
    }

    /// True if any slot starts at `pos`.
    pub fn has_slots_at(&self, pos: usize) -> bool {
        self.slots.get(pos).is_some_and(|s| !s.is_empty())
    }
}

/// Builds the syllable graph for `input` (expected lowercase; other bytes are left uncovered).
pub fn build_graph(input: &str, opts: &GraphOptions) -> SyllableGraph {
    let mut g = SyllableGraph {
        len: input.len(),
        slots: vec![Vec::new(); input.len() + 1],
    };
    match opts.scheme {
        Scheme::Full => build_full(input, opts, &mut g),
        Scheme::Shuangpin(sp) => build_shuangpin(input, sp, opts, &mut g),
    }
    for slots in &mut g.slots {
        slots.sort_by_key(|s| s.end);
    }
    g
}

fn letter_run_end(bytes: &[u8], start: usize, scheme: Scheme) -> usize {
    let mut end = start;
    while end < bytes.len() && scheme.is_syllable_key(bytes[end]) {
        end += 1;
    }
    end
}

fn build_full(input: &str, opts: &GraphOptions, g: &mut SyllableGraph) {
    let bytes = input.as_bytes();
    let n = bytes.len();
    for i in 0..n {
        if !bytes[i].is_ascii_lowercase() {
            continue;
        }
        let run_end = letter_run_end(bytes, i, opts.scheme);
        let at_end = run_end == n;
        // Exact syllables (+ fuzzy alternatives).
        for len in 1..=MAX_SYLLABLE_LEN.min(run_end - i) {
            if let Some(id) = syllable_id(&input[i..i + len]) {
                g.add_with_fuzzy(i, i + len, id, opts);
            }
        }
        // Jianpin abbreviation: an initial standing for any syllable that starts with it.
        let mut initials: Vec<&str> = Vec::new();
        if let Some(ini) = leading_initial(&input[i..run_end]) {
            initials.push(ini);
            if ini.len() == 2 {
                initials.push(&ini[..1]);
            }
        } else {
            // Zero-initial vowels abbreviate their own syllable family (`a` → an/ang/ai/ao).
            initials.push(&input[i..i + 1]);
        }
        for ini in initials {
            let end = i + ini.len();
            let is_last = end == n;
            // An initial directly followed by a vowel is the start of a full syllable, never an
            // abbreviation (`ji…` is not `j` + `i…`). This keeps Jianpin from bloating the lattice.
            if !is_last && matches!(bytes[end], b'a' | b'e' | b'i' | b'o' | b'u' | b'v') {
                continue;
            }
            let (penalty, kind) = if is_last {
                (opts.penalties.prefix, SlotKind::Prefix)
            } else {
                (opts.penalties.abbrev, SlotKind::Abbrev)
            };
            let family: Vec<SylId> = if leading_initial(ini).is_some() {
                let mut fam = syllables_with_initial(ini).to_vec();
                // In Jianpin a bare `z`/`c`/`s` also abbreviates `zh`/`ch`/`sh` (`wsm` → 为什么).
                if let Some(retro) = match ini {
                    "z" => Some("zh"),
                    "c" => Some("ch"),
                    "s" => Some("sh"),
                    _ => None,
                } {
                    fam.extend_from_slice(syllables_with_initial(retro));
                }
                fam
            } else {
                syllables_with_prefix(ini)
                    .into_iter()
                    .filter(|&s| {
                        crate::syllable::initial_of(crate::syllable::syllable_text(s)).is_empty()
                    })
                    .collect()
            };
            for s in family {
                for alt in std::iter::once(s).chain(opts.fuzzy.alternatives(s)) {
                    let p = if alt == s {
                        penalty
                    } else {
                        penalty + opts.penalties.fuzzy
                    };
                    g.add(i, end, alt, p, kind);
                }
            }
        }
        // Unfinished trailing syllable (`zho` → zhong/zhou).
        if at_end {
            for len in 2..=MAX_SYLLABLE_LEN.min(run_end - i) {
                if i + len != n {
                    continue;
                }
                let prefix = &input[i..n];
                // If the tail is already a complete syllable (`xian`), extending it (`xiang`) is
                // less likely than taking it as typed.
                let p = if syllable_id(prefix).is_some() {
                    opts.penalties.prefix + 1.5
                } else {
                    opts.penalties.prefix
                };
                for s in syllables_with_prefix(prefix) {
                    if crate::syllable::syllable_text(s).len() > prefix.len() {
                        g.add(i, n, s, p, SlotKind::Prefix);
                    }
                }
            }
        }
        // Bounded typo repairs for spans that are not syllables themselves.
        if opts.typo {
            for len in 3..=(MAX_SYLLABLE_LEN + 1).min(run_end - i) {
                let span = &input[i..i + len];
                if syllable_id(span).is_some() {
                    continue;
                }
                for (id, kind) in typo_repairs(span) {
                    let p = match kind {
                        TypoKind::Transposition => opts.penalties.typo_transposition,
                        TypoKind::Doubled => opts.penalties.typo_doubled,
                        TypoKind::Neighbour => opts.penalties.typo_neighbour,
                    };
                    g.add(i, i + len, id, p, SlotKind::Typo);
                }
            }
        }
    }
}

fn build_shuangpin(input: &str, sp: ShuangpinScheme, opts: &GraphOptions, g: &mut SyllableGraph) {
    let bytes = input.as_bytes();
    let n = bytes.len();
    for i in 0..n {
        if !opts.scheme.is_syllable_key(bytes[i]) {
            continue;
        }
        if i + 1 < n && opts.scheme.is_syllable_key(bytes[i + 1]) {
            for &id in sp.decode_pair(bytes[i], bytes[i + 1]) {
                g.add_with_fuzzy(i, i + 2, id, opts);
            }
        }
        if i + 1 == n {
            for id in sp.decode_single(bytes[i]) {
                g.add(i, n, id, opts.penalties.prefix, SlotKind::Prefix);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syllable::syllable_text;

    fn readings(g: &SyllableGraph, start: usize, end: usize) -> Vec<&'static str> {
        g.slots[start]
            .iter()
            .find(|s| s.end == end)
            .map(|s| s.choices.iter().map(|c| syllable_text(c.syl)).collect())
            .unwrap_or_default()
    }

    #[test]
    fn full_pinyin_segments() {
        let g = build_graph("xian", &GraphOptions::default());
        assert!(readings(&g, 0, 4).contains(&"xian"));
        assert!(readings(&g, 0, 2).contains(&"xi"));
        assert!(readings(&g, 2, 4).contains(&"an"));
    }

    #[test]
    fn jianpin_and_prefix() {
        let g = build_graph("wsm", &GraphOptions::default());
        assert!(readings(&g, 0, 1).contains(&"wei"));
        assert!(readings(&g, 1, 2).contains(&"shen"));
        assert!(readings(&g, 2, 3).contains(&"me"));
        let g = build_graph("zho", &GraphOptions::default());
        assert!(readings(&g, 0, 3).contains(&"zhong"));
    }

    #[test]
    fn shuangpin_pairs() {
        let opts = GraphOptions {
            scheme: Scheme::Shuangpin(ShuangpinScheme::Xiaohe),
            ..Default::default()
        };
        let g = build_graph("nihc", &opts);
        assert_eq!(readings(&g, 0, 2), vec!["ni"]);
        assert_eq!(readings(&g, 2, 4), vec!["hao"]);
    }

    #[test]
    fn typo_only_when_enabled() {
        let g = build_graph("nihoa", &GraphOptions::default());
        assert!(!readings(&g, 2, 5).contains(&"hao"));
        let opts = GraphOptions {
            typo: true,
            ..Default::default()
        };
        let g = build_graph("nihoa", &opts);
        assert!(readings(&g, 2, 5).contains(&"hao"));
    }
}
