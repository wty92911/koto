//! # koto-decoder
//!
//! A single-track, zero-switch bilingual decoder. One lattice holds Chinese words (reached through
//! the Pinyin syllable graph: Full Pinyin, Jianpin, Shuangpin, fuzzy and typo readings), English /
//! developer tokens matched directly on the raw keys, digits, user-taught phrases and a raw
//! fallback. A k-best Viterbi pass picks sentences; personal bonuses come in through the narrow
//! [`Personalizer`] trait so the decoder stays storage-agnostic.
//!
//! ```
//! use koto_decoder::{Decoder, DecoderConfig, DecodeContext, NoPersonalizer};
//! let dec = Decoder::new(DecoderConfig::default());
//! let cands = dec.decode("bangworeviewzhegepr", &DecodeContext::default(), &NoPersonalizer);
//! assert_eq!(cands[0].text, "帮我 review 这个 PR");
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod personal;
pub mod text;

use std::borrow::Cow;
use std::collections::HashMap;

use koto_lexicon::{EnLexicon, ZhLexicon};
use koto_phonetics::{
    FuzzyConfig, GraphOptions, PhoneticPenalties, Scheme, SlotKind, SyllableGraph, build_graph,
};

pub use personal::{DecodeContext, NoPersonalizer, Personalizer};
pub use text::{join_tokens, pangu_space};

/// What produced a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenKind {
    /// Chinese word from the base lexicon.
    Chinese,
    /// English / technical vocabulary token (canonical casing).
    English,
    /// A run of digits.
    Digits,
    /// A phrase the user taught (learned word or correction).
    User,
    /// Raw fallback text (keys passed through literally).
    Raw,
}

/// One token of a candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Output text.
    pub surface: String,
    /// Raw keys this token consumed.
    pub key: String,
    /// Start byte in the input.
    pub start: usize,
    /// End byte in the input.
    pub end: usize,
    /// Origin.
    pub kind: TokenKind,
}

/// A ranked conversion candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Display / commit text (Pangu-spaced).
    pub text: String,
    /// Tokens in order.
    pub tokens: Vec<Token>,
    /// Input bytes consumed from the start (equal to the input length for sentences).
    pub consumed: usize,
    /// Total lattice cost (lower is better).
    pub cost: f32,
    /// True if this candidate converts the whole input.
    pub sentence: bool,
}

/// Lattice weights (nats).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights {
    /// Cost added per token (favours fewer, longer words).
    pub word_penalty: f32,
    /// Extra cost for English words that are also a single Pinyin syllable (`ai`, `ping`).
    pub en_collision_single: f32,
    /// Extra cost for English words that can be spelled with several Pinyin syllables (`demo`).
    pub en_collision_multi: f32,
    /// Penalty for completing an unfinished English word at the end of input.
    pub en_completion: f32,
    /// Cost of a digit run.
    pub digit_cost: f32,
    /// Cost of one raw fallback character.
    pub raw_cost: f32,
    /// Base cost of a user-taught phrase before bonuses.
    pub user_phrase_base: f32,
    /// Maximum lattice edges kept per span.
    pub per_span_limit: usize,
    /// Maximum edges kept per span starting at position 0 (feeds the candidate list).
    pub first_span_limit: usize,
    /// Scale of the base-lexicon word-bigram bonus.
    pub bigram_weight: f32,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            word_penalty: 1.0,
            en_collision_single: 6.0,
            en_collision_multi: 3.0,
            en_completion: 2.5,
            digit_cost: 6.0,
            raw_cost: 12.0,
            user_phrase_base: 12.0,
            per_span_limit: 12,
            first_span_limit: 64,
            bigram_weight: 0.8,
        }
    }
}

/// Decoder configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoderConfig {
    /// Input scheme.
    pub scheme: Scheme,
    /// Fuzzy phonology.
    pub fuzzy: FuzzyConfig,
    /// Bounded typo tolerance.
    pub typo: bool,
    /// Pangu spacing between CJK and Latin/digits.
    pub pangu: bool,
    /// Allow English tokens inside Pinyin input.
    pub english: bool,
    /// Hypotheses kept per lattice node.
    pub beam: usize,
    /// Maximum candidates returned.
    pub max_candidates: usize,
    /// Maximum whole-input sentence alternatives.
    pub max_sentences: usize,
    /// Lattice weights.
    pub weights: Weights,
    /// Phonetic penalties.
    pub penalties: PhoneticPenalties,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            scheme: Scheme::Full,
            fuzzy: FuzzyConfig::none(),
            typo: false,
            pangu: true,
            english: true,
            beam: 8,
            max_candidates: 48,
            max_sentences: 3,
            weights: Weights::default(),
            penalties: PhoneticPenalties::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct Edge {
    start: usize,
    end: usize,
    surface: Cow<'static, str>,
    kind: TokenKind,
    cost: f32,
    /// True if every syllable was read exactly (no abbreviation / prefix / fuzzy / typo).
    exact: bool,
    /// True if some personal bigram may end in this edge.
    bigram_target: bool,
    /// Chinese word id for base-lexicon bigrams (`NO_WORD` otherwise).
    word: u32,
}

const NO_WORD: u32 = u32::MAX;

/// Maximum syllables in one Chinese word lookup.
const MAX_WORD_SYLLABLES: usize = 8;
/// Upper bound on accumulated phonetic penalty inside one word.
const MAX_WORD_PENALTY: f32 = 13.0;
/// Hard cap on lexicon DFS nodes per start position (worst-case latency guard).
const MAX_DFS_NODES: usize = 6000;

/// The bilingual lattice decoder.
#[derive(Debug, Clone)]
pub struct Decoder {
    config: DecoderConfig,
    zh: &'static ZhLexicon,
    en: &'static EnLexicon,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new(DecoderConfig::default())
    }
}

struct DfsState<'a> {
    graph: &'a SyllableGraph,
    input: &'a [u8],
    start: usize,
    limit: usize,
    nodes: usize,
    found: HashMap<usize, Vec<(u32, f32, bool)>>,
}

impl Decoder {
    /// Creates a decoder over the embedded lexicons.
    pub fn new(config: DecoderConfig) -> Self {
        Self {
            config,
            zh: ZhLexicon::embedded(),
            en: EnLexicon::embedded(),
        }
    }

    /// Current configuration.
    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    /// Mutable configuration.
    pub fn config_mut(&mut self) -> &mut DecoderConfig {
        &mut self.config
    }

    /// The English lexicon (canonical casing table).
    pub fn english(&self) -> &'static EnLexicon {
        self.en
    }

    /// The Chinese lexicon.
    pub fn chinese(&self) -> &'static ZhLexicon {
        self.zh
    }

    /// Decodes `input` (raw keys) into ranked candidates.
    pub fn decode(
        &self,
        input: &str,
        ctx: &DecodeContext,
        personal: &dyn Personalizer,
    ) -> Vec<Candidate> {
        let lower: String = input.chars().map(|c| c.to_ascii_lowercase()).collect();
        if lower.is_empty() || !lower.is_ascii() {
            return Vec::new();
        }
        let edges = self.build_edges(&lower, ctx, personal);
        self.search(input, &lower, &edges, ctx, personal)
    }

    fn graph_options(&self) -> GraphOptions {
        GraphOptions {
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            typo: self.config.typo,
            penalties: self.config.penalties,
        }
    }

    fn build_edges(
        &self,
        input: &str,
        ctx: &DecodeContext,
        personal: &dyn Personalizer,
    ) -> Vec<Vec<Edge>> {
        let bytes = input.as_bytes();
        let n = bytes.len();
        let w = self.config.weights;
        let graph = build_graph(input, &self.graph_options());
        let english_bias = personal.english_bias(ctx);
        let mut edges: Vec<Vec<Edge>> = vec![Vec::new(); n + 1];
        let mut phrase_buf = Vec::new();

        for start in 0..n {
            let mut out: Vec<Edge> = Vec::new();
            let b = bytes[start];
            let limit = if start == 0 {
                w.first_span_limit
            } else {
                w.per_span_limit
            };

            if b == b'\'' {
                out.push(Edge {
                    start,
                    end: start + 1,
                    surface: Cow::Borrowed(""),
                    kind: TokenKind::Raw,
                    cost: 0.0,
                    exact: true,
                    bigram_target: false,
                    word: NO_WORD,
                });
                edges[start] = out;
                continue;
            }

            // Chinese words through the syllable graph.
            if graph.has_slots_at(start) {
                let mut st = DfsState {
                    graph: &graph,
                    input: bytes,
                    start,
                    limit,
                    nodes: 0,
                    found: HashMap::new(),
                };
                self.dfs(&mut st, start, 0, self.zh.root(), 0.0, true);
                for (end, mut list) in st.found {
                    list.sort_by(|a, b| a.1.total_cmp(&b.1));
                    list.truncate(limit);
                    for (idx, cost, exact) in list {
                        let e = self.zh.entry(idx);
                        out.push(Edge {
                            start,
                            end,
                            surface: Cow::Borrowed(e.word),
                            kind: TokenKind::Chinese,
                            cost: cost + w.word_penalty,
                            exact,
                            bigram_target: false,
                            word: e.word_id,
                        });
                    }
                }
            }

            // English / technical tokens on the raw keys.
            if self.config.english && b.is_ascii_alphanumeric() {
                let mut end = start;
                while end < n && bytes[end].is_ascii_alphanumeric() {
                    end += 1;
                }
                let max_end = end.min(start + self.en.max_key_len());
                for e in start + 2..=max_end {
                    for entry in self.en.exact(&input[start..e]) {
                        let collision = match entry.pinyin_syllables {
                            Some(1) => w.en_collision_single,
                            Some(_) => w.en_collision_multi,
                            None => 0.0,
                        };
                        out.push(Edge {
                            start,
                            end: e,
                            surface: Cow::Borrowed(entry.surface.as_str()),
                            kind: TokenKind::English,
                            cost: entry.cost + collision + w.word_penalty,
                            exact: true,
                            bigram_target: false,
                            word: NO_WORD,
                        });
                    }
                }
                // Completion of an unfinished English word at the end of the input.
                if end == n && n - start >= 3 {
                    for entry in self.en.completions(&input[start..n], 3) {
                        let missing = entry.key.len() - (n - start);
                        out.push(Edge {
                            start,
                            end: n,
                            surface: Cow::Borrowed(entry.surface.as_str()),
                            kind: TokenKind::English,
                            cost: entry.cost
                                + w.en_completion
                                + 0.3 * missing as f32
                                + w.word_penalty,
                            exact: false,
                            bigram_target: false,
                            word: NO_WORD,
                        });
                    }
                }
            }

            // Digit runs.
            if b.is_ascii_digit() {
                let mut end = start;
                while end < n && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                out.push(Edge {
                    start,
                    end,
                    surface: Cow::Owned(input[start..end].to_owned()),
                    kind: TokenKind::Digits,
                    cost: w.digit_cost,
                    exact: true,
                    bigram_target: false,
                    word: NO_WORD,
                });
            }

            // User-taught phrases keyed by the exact raw keys.
            let max_user = personal.max_phrase_key_len().min(n - start);
            for e in start + 1..=start + max_user {
                phrase_buf.clear();
                personal.phrases_for_key(&input[start..e], ctx, &mut phrase_buf);
                for surface in phrase_buf.drain(..) {
                    out.push(Edge {
                        start,
                        end: e,
                        surface: Cow::Owned(surface),
                        kind: TokenKind::User,
                        cost: w.user_phrase_base + w.word_penalty,
                        exact: true,
                        bigram_target: false,
                        word: NO_WORD,
                    });
                }
            }

            // Raw single-character fallback keeps every input decodable.
            out.push(Edge {
                start,
                end: start + 1,
                surface: Cow::Owned((b as char).to_string()),
                kind: TokenKind::Raw,
                cost: w.raw_cost,
                exact: false,
                bigram_target: false,
                word: NO_WORD,
            });

            // Personal bonuses, then de-duplicate identical (end, surface) edges.
            for e in &mut out {
                if matches!(e.kind, TokenKind::Raw) {
                    continue;
                }
                let key = &input[e.start..e.end];
                let english = e.surface.is_ascii() && e.kind != TokenKind::Digits;
                e.cost -= personal.token_bonus(key, &e.surface, english, ctx);
                if english {
                    e.cost -= english_bias;
                }
                e.bigram_target = personal.has_bigram_to(&e.surface);
            }
            // A taught phrase that duplicates a lexicon token keeps the lexicon's cost (with the
            // personal bonus applied), so learning never bypasses collision penalties.
            out.sort_by(|a, b| {
                a.end
                    .cmp(&b.end)
                    .then(a.surface.cmp(&b.surface))
                    .then((a.kind == TokenKind::User).cmp(&(b.kind == TokenKind::User)))
                    .then(a.cost.total_cmp(&b.cost))
            });
            out.dedup_by(|later, earlier| {
                later.end == earlier.end && later.surface == earlier.surface
            });
            out.sort_by(|a, b| a.cost.total_cmp(&b.cost));
            edges[start] = out;
        }
        edges
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        &self,
        st: &mut DfsState<'_>,
        pos: usize,
        depth: usize,
        range: std::ops::Range<u32>,
        pen: f32,
        exact: bool,
    ) {
        let graph = st.graph;
        let Some(slots) = graph.slots.get(pos) else {
            return;
        };
        for slot in slots {
            let visit =
                |syl_range: std::ops::Range<u32>, p: f32, kind: SlotKind, st: &mut DfsState<'_>| {
                    if syl_range.is_empty() || st.nodes >= MAX_DFS_NODES {
                        return;
                    }
                    st.nodes += 1;
                    let new_pen = pen + p;
                    if new_pen > MAX_WORD_PENALTY {
                        return;
                    }
                    let new_exact = exact && kind == SlotKind::Exact;
                    let complete = self.zh.complete(syl_range.clone(), depth + 1);
                    let found = st.found.entry(slot.end).or_default();
                    for i in complete.clone().take(st.limit) {
                        found.push((i, self.zh.cost(i) + new_pen, new_exact));
                    }
                    if depth + 1 < MAX_WORD_SYLLABLES {
                        let mut next = slot.end;
                        while next < st.input.len() && st.input[next] == b'\'' {
                            next += 1;
                        }
                        if next < st.input.len() {
                            self.dfs(
                                st,
                                next,
                                depth + 1,
                                complete.end..syl_range.end,
                                new_pen,
                                new_exact,
                            );
                        }
                    }
                };
            if depth == 0 {
                for c in &slot.choices {
                    let sub = self.zh.first_syllable(c.syl);
                    visit(sub, c.penalty, c.kind, st);
                }
            } else if slot.choices.len() > 4
                && (range.end - range.start) < 4 * slot.choices.len() as u32
            {
                // Few entries left: walk their distinct next syllables and keep those in the slot.
                let mut i = self.zh.complete(range.clone(), depth).end;
                while i < range.end {
                    let syl = self.zh.key_at(i, depth);
                    let sub = self.zh.narrow(i..range.end, depth, syl);
                    if let Some(c) = slot.choices.iter().find(|c| c.syl == syl) {
                        visit(sub.clone(), c.penalty, c.kind, st);
                    }
                    i = sub.end.max(i + 1);
                }
            } else {
                for c in &slot.choices {
                    let sub = self.zh.narrow(range.clone(), depth, c.syl);
                    visit(sub, c.penalty, c.kind, st);
                }
            }
        }
        let _ = st.start;
    }

    fn search(
        &self,
        original: &str,
        input: &str,
        edges: &[Vec<Edge>],
        ctx: &DecodeContext,
        personal: &dyn Personalizer,
    ) -> Vec<Candidate> {
        let n = input.len();
        let beam = self.config.beam.max(1);
        #[derive(Clone, Copy)]
        struct Hyp {
            cost: f32,
            edge: (usize, usize),
            prev: usize,
        }
        const ROOT: usize = usize::MAX;
        let mut arena: Vec<Hyp> = Vec::with_capacity(n * beam * 2);
        let mut nodes: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        arena.push(Hyp {
            cost: 0.0,
            edge: (usize::MAX, usize::MAX),
            prev: ROOT,
        });
        nodes[0].push(0);

        let left_word = ctx
            .left_context
            .as_deref()
            .and_then(|w| self.zh.find_word_id(w))
            .unwrap_or(NO_WORD);
        let bigram_weight = self.config.weights.bigram_weight;
        let word_of = |arena: &Vec<Hyp>, h: usize| -> u32 {
            let hyp = arena[h];
            if hyp.prev == ROOT {
                left_word
            } else {
                edges[hyp.edge.0][hyp.edge.1].word
            }
        };
        let surface_of = |arena: &Vec<Hyp>, h: usize| -> Option<&str> {
            let hyp = arena[h];
            if hyp.prev == ROOT {
                ctx.left_context.as_deref()
            } else {
                Some(edges[hyp.edge.0][hyp.edge.1].surface.as_ref())
            }
        };

        for pos in 0..n {
            if nodes[pos].is_empty() {
                continue;
            }
            let hyps = nodes[pos].clone();
            for (ei, edge) in edges[pos].iter().enumerate() {
                for &h in &hyps {
                    let mut cost = arena[h].cost + edge.cost;
                    if edge.word != NO_WORD {
                        let prev = word_of(&arena, h);
                        if prev != NO_WORD {
                            cost -= bigram_weight * self.zh.bigram_bonus(prev, edge.word);
                        }
                    }
                    if edge.bigram_target
                        && let Some(prev) = surface_of(&arena, h)
                    {
                        cost -= personal.bigram_bonus(prev, &edge.surface);
                    }
                    let slot = &mut nodes[edge.end];
                    if slot.len() >= beam
                        && slot.last().is_some_and(|&worst| arena[worst].cost <= cost)
                    {
                        continue;
                    }
                    arena.push(Hyp {
                        cost,
                        edge: (pos, ei),
                        prev: h,
                    });
                    let id = arena.len() - 1;
                    let at = slot.partition_point(|&o| arena[o].cost <= cost);
                    slot.insert(at, id);
                    slot.truncate(beam);
                }
            }
        }

        let mut out: Vec<Candidate> = Vec::new();
        let best = nodes[n].first().map(|&h| arena[h].cost);
        for &h in &nodes[n] {
            if out.len() >= self.config.max_sentences {
                break;
            }
            if best.is_some_and(|b| arena[h].cost > b + 12.0) {
                break;
            }
            let mut tokens = Vec::new();
            let mut cur = h;
            while arena[cur].prev != ROOT {
                let (p, ei) = arena[cur].edge;
                let e = &edges[p][ei];
                if !e.surface.is_empty() {
                    tokens.push(Token {
                        surface: e.surface.to_string(),
                        key: original[e.start..e.end].to_owned(),
                        start: e.start,
                        end: e.end,
                        kind: e.kind,
                    });
                }
                cur = arena[cur].prev;
            }
            tokens.reverse();
            let tokens = merge_raw(tokens);
            let text = join_tokens(tokens.iter().map(|t| t.surface.as_str()), self.config.pangu);
            if out.iter().any(|c| c.text == text) {
                continue;
            }
            out.push(Candidate {
                text,
                tokens,
                consumed: n,
                cost: arena[h].cost,
                sentence: true,
            });
        }

        // Prefix words starting at the beginning: exact readings by length, then approximate ones.
        let mut words: Vec<&Edge> = edges[0]
            .iter()
            .filter(|e| !matches!(e.kind, TokenKind::Raw))
            .collect();
        words.sort_by(|a, b| {
            let ga = !(a.exact || a.kind == TokenKind::User);
            let gb = !(b.exact || b.kind == TokenKind::User);
            ga.cmp(&gb)
                .then(b.end.cmp(&a.end))
                .then(a.cost.total_cmp(&b.cost))
        });
        for e in words {
            if out.len() >= self.config.max_candidates {
                break;
            }
            if out
                .iter()
                .any(|c| c.text == e.surface && c.consumed == e.end)
            {
                continue;
            }
            out.push(Candidate {
                text: e.surface.to_string(),
                tokens: vec![Token {
                    surface: e.surface.to_string(),
                    key: original[e.start..e.end].to_owned(),
                    start: e.start,
                    end: e.end,
                    kind: e.kind,
                }],
                consumed: e.end,
                cost: e.cost,
                sentence: e.end == n,
            });
        }

        // Whole-input English words belong on the first page even when Pinyin readings win.
        let mut promote: Vec<usize> = out
            .iter()
            .enumerate()
            .skip(2)
            .filter(|(_, c)| {
                c.consumed == n && c.tokens.len() == 1 && c.tokens[0].kind == TokenKind::English
            })
            .map(|(i, _)| i)
            .collect();
        promote.truncate(2);
        for (k, i) in promote.into_iter().enumerate() {
            let c = out.remove(i);
            out.insert((2 + k).min(out.len()), c);
        }

        // The literal keys, so anything can always be typed as-is.
        if !out.iter().any(|c| c.text == original) {
            let lit = Candidate {
                text: original.to_owned(),
                tokens: vec![Token {
                    surface: original.to_owned(),
                    key: original.to_owned(),
                    start: 0,
                    end: n,
                    kind: TokenKind::Raw,
                }],
                consumed: n,
                cost: f32::INFINITY,
                sentence: true,
            };
            let at = out.len().min(5);
            out.insert(at, lit);
        }
        out.truncate(self.config.max_candidates);
        out
    }
}

fn merge_raw(tokens: Vec<Token>) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    for t in tokens {
        if t.kind == TokenKind::Raw
            && let Some(last) = out.last_mut()
            && last.kind == TokenKind::Raw
            && last.end == t.start
        {
            last.surface.push_str(&t.surface);
            last.key.push_str(&t.key);
            last.end = t.end;
            continue;
        }
        out.push(t);
    }
    out
}

#[cfg(test)]
mod tests;
