//! A tiny `key = value` configuration format (no extra dependencies).
//!
//! ```text
//! # ~/Library/Application Support/Koto/config.txt
//! scheme = full          # full | xiaohe | ziranma | microsoft
//! fuzzy = z,c,s          # all | none | z,c,s,l,in,en
//! typo = true
//! pangu = true
//! page_size = 7
//! learn = true
//! ```

use koto_phonetics::{FuzzyConfig, Scheme};

use crate::EngineConfig;

fn parse_bool(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

impl EngineConfig {
    /// Applies `key = value` lines on top of `self`. Unknown keys or bad values are reported.
    pub fn apply_kv(&mut self, text: &str) -> Vec<String> {
        let mut errors = Vec::new();
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                errors.push(format!("line {}: expected key = value", n + 1));
                continue;
            };
            let (k, v) = (k.trim(), v.trim());
            let ok = match k {
                "scheme" => Scheme::parse(v).map(|s| self.decoder.scheme = s).is_some(),
                "fuzzy" => FuzzyConfig::parse(v)
                    .map(|f| self.decoder.fuzzy = f)
                    .is_ok(),
                "typo" => parse_bool(v).map(|b| self.decoder.typo = b).is_some(),
                "pangu" => parse_bool(v).map(|b| self.decoder.pangu = b).is_some(),
                "english" => parse_bool(v).map(|b| self.decoder.english = b).is_some(),
                "learn" => parse_bool(v).map(|b| self.learn = b).is_some(),
                "pangu_across_commits" => parse_bool(v)
                    .map(|b| self.pangu_across_commits = b)
                    .is_some(),
                "page_size" => v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=9).contains(n))
                    .map(|n| self.page_size = n)
                    .is_some(),
                _ => false,
            };
            if !ok {
                errors.push(format!("line {}: invalid `{k} = {v}`", n + 1));
            }
        }
        errors
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kv() {
        let mut c = EngineConfig::default();
        let errs = c.apply_kv(
            "scheme = xiaohe\nfuzzy = z,in # comment\ntypo=on\npage_size = 5\nbogus = 1\n",
        );
        assert_eq!(errs.len(), 1);
        assert_eq!(c.page_size, 5);
        assert!(c.decoder.typo && c.decoder.fuzzy.z_zh && c.decoder.fuzzy.in_ing);
        assert_eq!(c.decoder.scheme.name(), "xiaohe");
    }
}
