//! Curated English / developer vocabulary with canonical casing.

use std::collections::HashMap;
use std::sync::OnceLock;

use koto_phonetics::min_full_syllables;

static EN_TECH: &str = include_str!("../data/en_tech.tsv");

/// One English lexicon entry.
#[derive(Debug, Clone, PartialEq)]
pub struct EnEntry {
    /// Canonical surface form (`GitHub`, `macOS`, `K8s`).
    pub surface: String,
    /// Lowercase typed key (`github`, `macos`, `k8s`).
    pub key: String,
    /// Frequency tier (1 = everyday … 3 = specialised).
    pub tier: u8,
    /// Base cost (negative log-probability scale shared with the Chinese lexicon).
    pub cost: f32,
    /// If the key can also be spelled as whole Pinyin syllables, how many (`demo` → 2, `ai` → 1).
    pub pinyin_syllables: Option<usize>,
}

/// The English lexicon.
#[derive(Debug, Default)]
pub struct EnLexicon {
    entries: Vec<EnEntry>,
    by_key: HashMap<String, Vec<usize>>,
    sorted_keys: Vec<(String, usize)>,
    max_key_len: usize,
}

/// Normalizes a surface into its typed key: lowercase ASCII alphanumerics only.
pub fn key_of(surface: &str) -> String {
    surface
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Base cost for a tier.
pub fn tier_cost(tier: u8) -> f32 {
    match tier {
        1 => 8.0,
        2 => 9.5,
        _ => 11.0,
    }
}

impl EnLexicon {
    /// The curated vocabulary compiled into this binary.
    pub fn embedded() -> &'static EnLexicon {
        static LEX: OnceLock<EnLexicon> = OnceLock::new();
        LEX.get_or_init(|| EnLexicon::parse(EN_TECH))
    }

    /// Parses the TSV format documented in `data/en_tech.tsv`.
    pub fn parse(text: &str) -> Self {
        let mut lex = EnLexicon::default();
        for line in text.lines() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let mut cols = line.split('\t');
            let Some(surface) = cols.next().map(str::trim) else {
                continue;
            };
            let tier = cols
                .next()
                .and_then(|t| t.trim().parse::<u8>().ok())
                .unwrap_or(2);
            let keys: Vec<String> = match cols.next() {
                Some(k) if !k.trim().is_empty() => k.split(',').map(key_of).collect(),
                _ => vec![key_of(surface)],
            };
            for key in keys {
                if key.len() < 2 {
                    continue;
                }
                lex.push(surface, &key, tier);
            }
        }
        lex.sorted_keys.sort();
        lex
    }

    fn push(&mut self, surface: &str, key: &str, tier: u8) {
        let idx = self.entries.len();
        self.entries.push(EnEntry {
            surface: surface.to_owned(),
            key: key.to_owned(),
            tier,
            cost: tier_cost(tier),
            pinyin_syllables: min_full_syllables(key),
        });
        self.by_key.entry(key.to_owned()).or_default().push(idx);
        self.sorted_keys.push((key.to_owned(), idx));
        self.max_key_len = self.max_key_len.max(key.len());
    }

    /// Number of entries (one per surface/key pair).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Longest key length in bytes.
    pub fn max_key_len(&self) -> usize {
        self.max_key_len
    }

    /// Entries whose key equals `key` exactly (lowercase).
    pub fn exact(&self, key: &str) -> impl Iterator<Item = &EnEntry> {
        self.by_key
            .get(key)
            .into_iter()
            .flatten()
            .map(|&i| &self.entries[i])
    }

    /// Entries whose key starts with `prefix` and is strictly longer, cheapest first.
    pub fn completions(&self, prefix: &str, limit: usize) -> Vec<&EnEntry> {
        let start = self
            .sorted_keys
            .partition_point(|(k, _)| k.as_str() < prefix);
        let mut out: Vec<&EnEntry> = self.sorted_keys[start..]
            .iter()
            .take_while(|(k, _)| k.starts_with(prefix))
            .filter(|(k, _)| k.len() > prefix.len())
            .map(|(_, i)| &self.entries[*i])
            .collect();
        out.sort_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then(a.key.len().cmp(&b.key.len()))
        });
        out.truncate(limit);
        out
    }

    /// Canonical casing for a word typed in any case (`github` → `GitHub`).
    pub fn canonical(&self, word: &str) -> Option<&str> {
        self.exact(&key_of(word))
            .min_by(|a, b| a.cost.total_cmp(&b.cost))
            .map(|e| e.surface.as_str())
    }

    /// All entries.
    pub fn entries(&self) -> &[EnEntry] {
        &self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_casing() {
        let en = EnLexicon::embedded();
        assert!(en.len() > 400);
        assert_eq!(en.canonical("github"), Some("GitHub"));
        assert_eq!(en.canonical("MACOS"), Some("macOS"));
        assert_eq!(en.canonical("k8s"), Some("K8s"));
        assert_eq!(en.canonical("pr"), Some("PR"));
        assert_eq!(en.canonical("rust"), Some("Rust"));
        assert_eq!(en.canonical("applesilicon"), Some("Apple Silicon"));
        assert_eq!(en.canonical("cpp"), Some("C++"));
    }

    #[test]
    fn collisions_and_completions() {
        let en = EnLexicon::embedded();
        let demo = en.exact("demo").next().unwrap();
        assert_eq!(demo.pinyin_syllables, Some(2));
        let review = en.exact("review").next().unwrap();
        assert_eq!(review.pinyin_syllables, None);
        let comps: Vec<_> = en
            .completions("kube", 5)
            .iter()
            .map(|e| e.surface.as_str())
            .collect();
        assert!(comps.contains(&"Kubernetes"));
    }
}
