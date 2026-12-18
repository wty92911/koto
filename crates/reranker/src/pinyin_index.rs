//! Pinyin-to-Qwen-Token index over a Qwen2 tokenizer vocabulary + `koto-lexicon`.
//!
//! Built once on model load (~50-100 ms):
//! * Maps EVERY pure-CJK token in Qwen2's 151K BPE vocabulary (single chars AND all multi-char
//!   BPE tokens such as `"有个"`, `"这张"`, `"还会"`, `"一律"` — even those absent from `jieba` —
//!   plus 2-3 byte fallback encodings for rare Hanzi) into a syllable-keyed trie.
//! * Maps ASCII English/developer words in Qwen2's vocab (both bare `"review"` and space-prefixed
//!   `" review"` variants) alongside `EnLexicon`'s canonical casing table.

use std::collections::{HashMap, HashSet};

use koto_lexicon::{EnLexicon, ZhLexicon};
use koto_phonetics::{SylId, min_full_syllables};
use tokenizers::Tokenizer;

/// One token (or short multi-token sequence for rare Hanzi / multi-piece English words)
/// mapped from a Pinyin syllable sequence or ASCII key.
#[derive(Debug, Clone)]
pub struct VocabEdge {
    /// Qwen2 token IDs to emit (length 1 for >99% of common Chinese/English tokens).
    pub token_ids: Vec<u32>,
    /// Display surface (trimmed, canonical casing for English).
    pub surface: String,
    /// Soft reading / channel prior penalty (nats, >= 0; lower is more common).
    pub prior_penalty: f32,
    /// Lexicon unigram cost used for frequency-ordered truncation.
    pub lex_cost: f32,
}

#[derive(Default)]
struct TrieNode {
    children: HashMap<SylId, usize>,
    edges: Vec<VocabEdge>,
}

/// English token variants indexed by lowercase ASCII key.
#[derive(Debug, Clone)]
pub struct EnVocabEntry {
    /// Canonical display surface (e.g. `"GitHub"`, `"PR"`, `"review"`).
    pub surface: String,
    /// Tokenization variants to compete in beam search (e.g. bare `"review"` and `" review"`).
    pub variants: Vec<Vec<u32>>,
    /// True if the key can also be parsed as valid Chinese full Pinyin syllables.
    pub pinyin_collision: Option<usize>,
}

/// Precomputed mapping from Pinyin syllables & ASCII keys to Qwen2 vocabulary token IDs.
pub struct TokenPinyinIndex {
    nodes: Vec<TrieNode>,
    english: HashMap<String, EnVocabEntry>,
    max_en_len: usize,
}

fn is_hanzi(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF)
}

fn is_pure_hanzi(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_hanzi)
}

fn is_clean_ascii_word(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes.len() > 20 {
        return false;
    }
    bytes.iter().all(|b| b.is_ascii_alphabetic())
}

fn insert_trie_edge(nodes: &mut Vec<TrieNode>, syls: &[SylId], edge: VocabEdge) {
    let mut cur = 0usize;
    for &s in syls {
        let next = if let Some(&child) = nodes[cur].children.get(&s) {
            child
        } else {
            let idx = nodes.len();
            nodes.push(TrieNode::default());
            nodes[cur].children.insert(s, idx);
            idx
        };
        cur = next;
    }
    if let Some(existing) = nodes[cur]
        .edges
        .iter_mut()
        .find(|e| e.surface == edge.surface)
    {
        if edge.prior_penalty < existing.prior_penalty {
            *existing = edge;
        }
    } else {
        nodes[cur].edges.push(edge);
    }
}

impl TokenPinyinIndex {
    /// Builds the Pinyin/English -> Qwen2 token index from `tokenizer.json` and embedded lexicons.
    pub fn build(tokenizer: &Tokenizer) -> Self {
        let zh = ZhLexicon::embedded();
        let en = EnLexicon::embedded();
        let vocab_size = tokenizer.get_vocab_size(false);

        // 1. Scan Qwen2 vocabulary once to collect pure-CJK single tokens and ASCII English tokens.
        let mut cjk_tok: HashMap<String, u32> = HashMap::with_capacity(48_000);
        let mut en_tok_raw: HashMap<String, Vec<(bool, String, u32)>> =
            HashMap::with_capacity(24_000);

        for tid in 0..vocab_size as u32 {
            let Ok(decoded) = tokenizer.decode(&[tid], false) else {
                continue;
            };
            if decoded.is_empty() || decoded.contains('\u{FFFD}') {
                continue;
            }
            if is_pure_hanzi(&decoded) && decoded.chars().count() <= 6 {
                cjk_tok.entry(decoded).or_insert(tid);
                continue;
            }
            let (has_space, trimmed) = match decoded.strip_prefix(' ') {
                Some(rest) => (true, rest),
                None => (false, decoded.as_str()),
            };
            if is_clean_ascii_word(trimmed) {
                let lower = trimmed.to_ascii_lowercase();
                en_tok_raw
                    .entry(lower)
                    .or_default()
                    .push((has_space, trimmed.to_owned(), tid));
            }
        }

        // 2. Collect per-character readings and minimum Simplified-corpus cost from `ZhLexicon`.
        //    In `zh_base.tsv.gz`, Simplified chars have cost ~4..11, whereas Traditional-only
        //    chars (這/夠/溫/軟/國/說/還/過) have freq <= 40 (cost > 13.0) and archaic heteronym
        //    readings (可/ge, 万/mo, 信/shen, 叶/xie, 而/neng, 台/yi) have ~0.1x freq (rel ~2.30).
        let mut char_readings: HashMap<char, Vec<(SylId, f32)>> = HashMap::with_capacity(16_000);
        let mut char_min_cost: HashMap<char, f32> = HashMap::with_capacity(16_000);

        for i in 0..zh.len() as u32 {
            if zh.key_len(i) == 1 {
                let e = zh.entry(i);
                let mut chs = e.word.chars();
                if let (Some(ch), None) = (chs.next(), chs.next()) {
                    let syl = zh.key_at(i, 0);
                    let list = char_readings.entry(ch).or_default();
                    if !list.iter().any(|(s, _)| *s == syl) {
                        list.push((syl, e.cost));
                    }
                    char_min_cost
                        .entry(ch)
                        .and_modify(|m| {
                            if e.cost < *m {
                                *m = e.cost;
                            }
                        })
                        .or_insert(e.cost);
                }
            }
        }
        for list in char_readings.values_mut() {
            list.sort_by(|a, b| a.1.total_cmp(&b.1));
        }

        // 3. Populate Chinese syllable trie from `ZhLexicon` (exact dictionary readings first).
        let mut nodes = vec![TrieNode::default()];
        let mut indexed_multi_words: HashSet<String> = HashSet::with_capacity(32_000);
        let mut seen_single: HashSet<(SylId, char)> = HashSet::with_capacity(24_000);

        for i in 0..zh.len() as u32 {
            let klen = zh.key_len(i);
            if klen == 0 || klen > 6 {
                continue;
            }
            let entry = zh.entry(i);
            let word = entry.word;
            let token_ids = if let Some(&tid) = cjk_tok.get(word) {
                vec![tid]
            } else if klen == 1 && word.chars().count() == 1 {
                if let Ok(enc) = tokenizer.encode(word, false) {
                    let ids = enc.get_ids();
                    if ids.is_empty() || ids.len() > 3 {
                        continue;
                    }
                    ids.to_vec()
                } else {
                    continue;
                }
            } else {
                continue;
            };

            let syls = zh.key(i);
            let prior_penalty = if klen == 1 {
                let Some(ch) = word.chars().next() else {
                    continue;
                };
                if !seen_single.insert((syls[0], ch)) {
                    continue;
                }
                let min_c = char_min_cost.get(&ch).copied().unwrap_or(entry.cost);
                let rel = (entry.cost - min_c).clamp(0.0, 6.0);
                // Calibrated polyphone penalty (~3.8 nats for 0.1x archaic readings like 可/ge,
                // 万/mo, 信/shen, 叶/xie, 而/neng, 台/yi) + Traditional/ultra-rare char guard.
                let poly_pen = 1.65 * rel;
                let rare_pen = if min_c > 13.0 {
                    4.2
                } else if min_c > 11.8 {
                    1.2
                } else {
                    0.0
                };
                poly_pen + rare_pen
            } else {
                indexed_multi_words.insert(word.to_owned());
                // Penalize Traditional-only multi-char tokens when targeting Simplified Chinese.
                let has_trad = word
                    .chars()
                    .any(|ch| char_min_cost.get(&ch).copied().unwrap_or(16.0) > 13.0);
                if has_trad { 4.8 } else { 0.0 }
            };

            insert_trie_edge(
                &mut nodes,
                &syls,
                VocabEdge {
                    token_ids,
                    surface: word.to_owned(),
                    prior_penalty,
                    lex_cost: entry.cost,
                },
            );
        }

        // 3b. CRITICAL FOR BPE MODELS: Index ALL remaining multi-character pure-CJK tokens in
        //     Qwen2.5's own vocabulary (e.g. "有个", "这张", "还会", "我就", "的是", "都是") that
        //     were absent from `jieba`! Because Qwen2.5's BPE always merges them into 1 token,
        //     leaving them out forces unnatural 2-token splits with catastrophically low LM probs.
        for (word, &tid) in &cjk_tok {
            let nchars = word.chars().count();
            if !(2..=6).contains(&nchars) || indexed_multi_words.contains(word) {
                continue;
            }
            // Build up to 4 syllable combinations using each character's top primary readings.
            let mut combos: Vec<(Vec<SylId>, f32)> = vec![(Vec::with_capacity(nchars), 0.0)];
            let mut ok = true;
            let mut sum_cost = 0.0f32;
            let mut has_trad = false;
            for ch in word.chars() {
                let Some(rds) = char_readings.get(&ch) else {
                    ok = false;
                    break;
                };
                let min_c = char_min_cost.get(&ch).copied().unwrap_or(16.0);
                sum_cost += min_c;
                if min_c > 13.0 {
                    has_trad = true;
                }
                // Keep primary reading + at most 1 genuinely common alternative (within +1.9 nats,
                // excluding 0.1x archaic readings at +2.30 nats!).
                let valid: Vec<(SylId, f32)> = rds
                    .iter()
                    .take(2)
                    .filter(|(_, c)| *c <= min_c + 1.95)
                    .map(|&(s, c)| (s, 1.2 * (c - min_c).max(0.0)))
                    .collect();
                if valid.is_empty() {
                    ok = false;
                    break;
                }
                let mut next_combos = Vec::new();
                for (prefix, p_pen) in &combos {
                    for &(s, s_pen) in &valid {
                        let mut v = prefix.clone();
                        v.push(s);
                        next_combos.push((v, p_pen + s_pen));
                    }
                }
                next_combos.sort_by(|a, b| a.1.total_cmp(&b.1));
                next_combos.truncate(4);
                combos = next_combos;
            }
            if !ok {
                continue;
            }
            let trad_pen = if has_trad { 4.8 } else { 0.0 };
            let avg_cost = sum_cost / nchars as f32;
            for (syls, c_pen) in combos {
                insert_trie_edge(
                    &mut nodes,
                    &syls,
                    VocabEdge {
                        token_ids: vec![tid],
                        surface: word.clone(),
                        prior_penalty: c_pen + trad_pen,
                        lex_cost: avg_cost,
                    },
                );
            }
        }

        // Sort edges at each trie node by (lex_cost + prior_penalty) so high-frequency Simplified
        // characters & words always come first and never get truncated by rare/archaic Hanzi.
        for node in &mut nodes {
            node.edges.sort_by(|a, b| {
                (a.lex_cost + a.prior_penalty)
                    .total_cmp(&(b.lex_cost + b.prior_penalty))
                    .then(a.token_ids.len().cmp(&b.token_ids.len()))
            });
            if node.edges.len() > 80 {
                node.edges.truncate(80);
            }
        }

        // 4. Populate English / developer token table (EnLexicon + Qwen2 native English words).
        let mut english: HashMap<String, EnVocabEntry> = HashMap::with_capacity(8_000);
        let mut max_en_len = 0usize;

        let encode_variants = |surface: &str,
                               lower: &str,
                               raw_map: &HashMap<String, Vec<(bool, String, u32)>>,
                               tok: &Tokenizer|
         -> Vec<Vec<u32>> {
            let mut vars: Vec<Vec<u32>> = Vec::new();
            if let Some(list) = raw_map.get(lower) {
                for &want_space in &[true, false] {
                    if let Some((_, _, tid)) = list
                        .iter()
                        .find(|(sp, s, _)| *sp == want_space && s == surface)
                        .or_else(|| {
                            list.iter()
                                .find(|(sp, s, _)| *sp == want_space && s == lower)
                        })
                    {
                        let v = vec![*tid];
                        if !vars.contains(&v) {
                            vars.push(v);
                        }
                    }
                }
            }
            if vars.is_empty() {
                for candidate in [format!(" {surface}"), surface.to_owned()] {
                    if let Ok(enc) = tok.encode(candidate, false) {
                        let ids = enc.get_ids();
                        if !ids.is_empty() && ids.len() <= 4 {
                            let v = ids.to_vec();
                            if !vars.contains(&v) {
                                vars.push(v);
                            }
                        }
                    }
                }
            }
            vars
        };

        for entry in en.entries() {
            let key = entry.key.as_str();
            if english.contains_key(key) {
                continue;
            }
            let vars = encode_variants(&entry.surface, key, &en_tok_raw, tokenizer);
            if vars.is_empty() {
                continue;
            }
            max_en_len = max_en_len.max(key.len());
            english.insert(
                key.to_owned(),
                EnVocabEntry {
                    surface: entry.surface.clone(),
                    variants: vars,
                    pinyin_collision: entry.pinyin_syllables,
                },
            );
        }

        for (lower, list) in &en_tok_raw {
            if lower.len() < 3 || english.contains_key(lower) {
                continue;
            }
            let Some((_, best_surf, _)) =
                list.iter()
                    .find(|(sp, s, _)| *sp && s == lower)
                    .or_else(|| {
                        list.iter().find(|(sp, s, _)| {
                            *sp && s.chars().next().is_some_and(char::is_uppercase)
                        })
                    })
            else {
                continue;
            };
            let surface = if list.iter().any(|(sp, s, _)| *sp && s == lower) {
                lower.clone()
            } else {
                best_surf.clone()
            };
            let vars = encode_variants(&surface, lower, &en_tok_raw, tokenizer);
            if vars.is_empty() {
                continue;
            }
            let collision = min_full_syllables(lower);
            max_en_len = max_en_len.max(lower.len());
            english.insert(
                lower.clone(),
                EnVocabEntry {
                    surface,
                    variants: vars,
                    pinyin_collision: collision,
                },
            );
        }

        Self {
            nodes,
            english,
            max_en_len,
        }
    }

    /// Root node index of the Chinese syllable trie.
    #[inline]
    pub fn root(&self) -> usize {
        0
    }

    /// Child node for `syl`, if any.
    #[inline]
    pub fn child(&self, node: usize, syl: SylId) -> Option<usize> {
        self.nodes[node].children.get(&syl).copied()
    }

    /// Chinese token edges ending at `node`.
    #[inline]
    pub fn edges(&self, node: usize) -> &[VocabEdge] {
        &self.nodes[node].edges
    }

    /// Looks up an English word by exact lowercase ASCII key.
    #[inline]
    pub fn english_exact(&self, key: &str) -> Option<&EnVocabEntry> {
        self.english.get(key)
    }

    /// Maximum English key length indexed.
    #[inline]
    pub fn max_en_len(&self) -> usize {
        self.max_en_len
    }
}
