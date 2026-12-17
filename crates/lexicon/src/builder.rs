//! Builds Koto's base Chinese word list (`data/zh_base.tsv.gz`) from permissive open sources.
//!
//! Inputs (all MIT licensed, see `NOTICE`):
//! * `jieba` `dict.txt` — `word freq pos` word frequencies,
//! * `phrase-pinyin-data` `large_pinyin.txt` — `word: pin yin` word-level readings,
//! * `pinyin-data` `pinyin.txt` — `U+XXXX: a,b  # 字` per-character readings (most common first).
//!
//! * HanLP `CoreNatureDictionary.ngram.txt` (Apache-2.0) — People's Daily word-bigram counts.
//!
//! [`build_zh_table`] writes rows `word<TAB>space separated toneless syllables<TAB>frequency`;
//! [`build_bigram_table`] writes rows `prev<TAB>next<TAB>bonus×100` where the bonus is the
//! interpolated bigram log-likelihood gain over the unigram model.

use std::collections::HashMap;
use std::fmt::Write as _;

use koto_phonetics::{strip_tones, syllable_id};

/// Tunables for [`build_zh_table`].
#[derive(Debug, Clone, Copy)]
pub struct BuildOptions {
    /// Minimum jieba frequency for multi-character words.
    pub min_word_freq: u64,
    /// Include `large_pinyin` phrases absent from jieba (2..=max chars) at frequency 1.
    pub max_extra_phrase_chars: usize,
    /// …but only if every character is reasonably common on its own (jieba frequency).
    pub min_extra_char_freq: u64,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            min_word_freq: 5,
            max_extra_phrase_chars: 4,
            min_extra_char_freq: 200,
        }
    }
}

/// Statistics reported by the builder.
#[derive(Debug, Clone, Default)]
pub struct BuildStats {
    /// Single-character rows.
    pub chars: usize,
    /// Multi-character rows from jieba.
    pub words: usize,
    /// Rows from `large_pinyin` only.
    pub extra_phrases: usize,
    /// Jieba words dropped because no reading could be derived.
    pub skipped: usize,
}

fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn normalize_syllables(raw: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for s in raw.split_whitespace() {
        let t = strip_tones(s);
        let t = match t.as_str() {
            "lue" => "lve".to_owned(),
            "nue" => "nve".to_owned(),
            _ => t,
        };
        syllable_id(&t)?;
        out.push(t);
    }
    Some(out)
}

/// Parses `pinyin-data` into `char → readings` (deduplicated, most common first).
pub fn parse_char_readings(text: &str) -> HashMap<char, Vec<String>> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((code, rest)) = line.split_once(':') else {
            continue;
        };
        let Some(hex) = code.trim().strip_prefix("U+") else {
            continue;
        };
        let Some(ch) = u32::from_str_radix(hex, 16).ok().and_then(char::from_u32) else {
            continue;
        };
        if !is_cjk(ch) {
            continue;
        }
        let readings = rest.split('#').next().unwrap_or("");
        let mut list: Vec<String> = Vec::new();
        for r in readings.split(',') {
            if let Some(mut syls) = normalize_syllables(r)
                && syls.len() == 1
            {
                let s = syls.remove(0);
                if !list.contains(&s) {
                    list.push(s);
                }
            }
        }
        if !list.is_empty() {
            map.insert(ch, list);
        }
    }
    map
}

/// Parses `phrase-pinyin-data` into `word → syllables`.
pub fn parse_phrase_readings(text: &str) -> HashMap<String, Vec<String>> {
    let mut map = HashMap::new();
    for line in text.lines() {
        if line.starts_with('#') {
            continue;
        }
        let Some((word, py)) = line.split_once(':') else {
            continue;
        };
        let word = word.trim();
        if word.chars().count() < 2 || !word.chars().all(is_cjk) {
            continue;
        }
        if let Some(syls) = normalize_syllables(py)
            && syls.len() == word.chars().count()
        {
            map.entry(word.to_owned()).or_insert(syls);
        }
    }
    map
}

/// Parses jieba `dict.txt` into `word → frequency`.
pub fn parse_jieba(text: &str) -> HashMap<String, u64> {
    let mut map: HashMap<String, u64> = HashMap::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(word), Some(freq)) = (it.next(), it.next()) else {
            continue;
        };
        let Ok(freq) = freq.parse::<u64>() else {
            continue;
        };
        if word.chars().all(is_cjk) {
            *map.entry(word.to_owned()).or_default() += freq;
        }
    }
    map
}

/// Builds the TSV body. Rows are sorted by word then reading for reproducible output.
pub fn build_zh_table(
    jieba: &HashMap<String, u64>,
    phrases: &HashMap<String, Vec<String>>,
    chars: &HashMap<char, Vec<String>>,
    opts: BuildOptions,
) -> (String, BuildStats) {
    let mut stats = BuildStats::default();
    let mut rows: Vec<(String, String, u64)> = Vec::new();

    // How often each (char, reading) occurs inside known words, weighted by word frequency.
    let mut usage: HashMap<(char, &str), f64> = HashMap::new();
    for (word, syls) in phrases {
        let f = jieba.get(word).copied().unwrap_or(1) as f64;
        for (c, s) in word.chars().zip(syls) {
            *usage.entry((c, s.as_str())).or_default() += f;
        }
    }

    // Single characters: split the standalone frequency across readings by a blend of the
    // source's "most common first" order and in-word usage.
    let mut char_list: Vec<_> = chars.iter().collect();
    char_list.sort_by_key(|(c, _)| **c);
    for (c, readings) in char_list {
        let base = jieba.get(&c.to_string()).copied().unwrap_or(1).max(1) as f64;
        let prior: Vec<f64> = (0..readings.len())
            .map(|i| match i {
                0 => 1.0,
                1 => 0.15,
                2 => 0.05,
                _ => 0.02,
            })
            .collect();
        let prior_sum: f64 = prior.iter().sum();
        let use_counts: Vec<f64> = readings
            .iter()
            .map(|r| usage.get(&(*c, r.as_str())).copied().unwrap_or(0.0) + 1.0)
            .collect();
        let use_sum: f64 = use_counts.iter().sum();
        for (i, r) in readings.iter().enumerate() {
            let share = 0.7 * prior[i] / prior_sum + 0.3 * use_counts[i] / use_sum;
            let f = (base * share).round().max(1.0) as u64;
            rows.push((c.to_string(), r.clone(), f));
            stats.chars += 1;
        }
    }

    // Multi-character jieba words.
    for (word, &freq) in jieba {
        let n = word.chars().count();
        if n < 2 || freq < opts.min_word_freq {
            continue;
        }
        let syls = if let Some(s) = phrases.get(word) {
            Some(s.clone())
        } else {
            word.chars()
                .map(|c| chars.get(&c).and_then(|r| r.first().cloned()))
                .collect::<Option<Vec<_>>>()
        };
        match syls {
            Some(s) if s.len() == n => {
                rows.push((word.clone(), s.join(" "), freq));
                stats.words += 1;
            }
            _ => stats.skipped += 1,
        }
    }

    // Extra idioms / phrases with known readings but no jieba frequency.
    for (word, syls) in phrases {
        let n = word.chars().count();
        if n > opts.max_extra_phrase_chars || jieba.contains_key(word) {
            continue;
        }
        let common = word
            .chars()
            .all(|c| jieba.get(&c.to_string()).copied().unwrap_or(0) >= opts.min_extra_char_freq);
        if !common {
            continue;
        }
        rows.push((word.clone(), syls.join(" "), 1));
        stats.extra_phrases += 1;
    }

    rows.sort();
    rows.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    let mut out = String::with_capacity(rows.len() * 24);
    out.push_str("# Koto base Chinese lexicon. Generated by `koto dict-build`; see NOTICE.\n");
    for (w, p, f) in rows {
        let _ = writeln!(out, "{w}\t{p}\t{f}");
    }
    (out, stats)
}

/// Statistics reported by [`build_bigram_table`].
#[derive(Debug, Clone, Default)]
pub struct BigramStats {
    /// Pairs read.
    pub read: usize,
    /// Pairs kept.
    pub kept: usize,
}

/// Builds the bigram-bonus TSV from HanLP `word@word count` lines.
///
/// `bonus = ln(1 + μ · P(next|prev) / P_unigram(next))`, kept when the pair was seen at least
/// `min_count` times and the bonus is at least `min_bonus` nats. Both words must be in `vocab`.
pub fn build_bigram_table(
    ngram_text: &str,
    jieba: &HashMap<String, u64>,
    vocab: &std::collections::HashSet<String>,
    min_count: u64,
    min_bonus: f64,
) -> (String, BigramStats) {
    const MU: f64 = 2.0;
    const MAX_BONUS: f64 = 8.0;
    let mut stats = BigramStats::default();
    let mut pairs: Vec<(&str, &str, u64)> = Vec::new();
    let mut left_totals: HashMap<&str, u64> = HashMap::new();
    for line in ngram_text.lines() {
        let mut it = line.split_whitespace();
        let (Some(pair), Some(count)) = (it.next(), it.next()) else {
            continue;
        };
        let Ok(count) = count.parse::<u64>() else {
            continue;
        };
        let Some((a, b)) = pair.split_once('@') else {
            continue;
        };
        stats.read += 1;
        *left_totals.entry(a).or_default() += count;
        if count >= min_count && vocab.contains(a) && vocab.contains(b) {
            pairs.push((a, b, count));
        }
    }
    let total: f64 = jieba.values().sum::<u64>().max(1) as f64;
    let mut rows: Vec<(&str, &str, u32)> = Vec::new();
    for (a, b, c) in pairs {
        let p_cond = c as f64 / left_totals[a].max(1) as f64;
        let p_uni = jieba.get(b).copied().unwrap_or(1).max(1) as f64 / total;
        let bonus = (1.0 + MU * p_cond / p_uni).ln().min(MAX_BONUS);
        if bonus >= min_bonus {
            rows.push((a, b, (bonus * 100.0).round() as u32));
        }
    }
    rows.sort();
    stats.kept = rows.len();
    let mut out = String::with_capacity(rows.len() * 16);
    out.push_str(
        "# Koto Chinese word-bigram bonuses. Generated by `koto dict-build`; see NOTICE.\n",
    );
    for (a, b, q) in rows {
        let _ = writeln!(out, "{a}\t{b}\t{q}");
    }
    (out, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_rows_with_readings() {
        let jieba = parse_jieba("银行 100 n\n行 50 v\n今天 80 t\n");
        let phrases = parse_phrase_readings("银行: yín háng\n");
        let chars = parse_char_readings(
            "U+884C: xíng,háng  # 行\nU+4ECA: jīn  # 今\nU+5929: tiān  # 天\nU+94F6: yín  # 银\n",
        );
        let (tsv, stats) = build_zh_table(&jieba, &phrases, &chars, BuildOptions::default());
        assert!(tsv.contains("银行\tyin hang\t100"));
        assert!(tsv.contains("今天\tjin tian\t80"));
        assert!(tsv.contains("行\txing\t"));
        assert!(tsv.contains("行\thang\t"));
        assert_eq!(stats.words, 2);
    }

    #[test]
    fn bigram_bonus_rows() {
        let jieba = parse_jieba("这 100 r\n是 400 v\n时 50 n\n");
        let vocab: std::collections::HashSet<String> =
            ["这", "是", "时"].iter().map(|s| s.to_string()).collect();
        let (tsv, stats) = build_bigram_table("这@是 40\n这@时 1\n", &jieba, &vocab, 3, 0.1);
        assert_eq!(stats.read, 2);
        assert_eq!(stats.kept, 1);
        assert!(tsv.contains("这\t是\t"));
    }
}
