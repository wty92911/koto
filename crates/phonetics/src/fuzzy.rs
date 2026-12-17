//! Configurable fuzzy phonology (模糊音).

use crate::syllable::{SylId, split_syllable, syllable_id, syllable_text};

/// Which fuzzy-phonology pairs are treated as interchangeable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FuzzyConfig {
    /// `z` ↔ `zh`
    pub z_zh: bool,
    /// `c` ↔ `ch`
    pub c_ch: bool,
    /// `s` ↔ `sh`
    pub s_sh: bool,
    /// `l` ↔ `n`
    pub l_n: bool,
    /// `in` ↔ `ing`
    pub in_ing: bool,
    /// `en` ↔ `eng`
    pub en_eng: bool,
}

impl FuzzyConfig {
    /// No fuzzy pairs (the default).
    pub fn none() -> Self {
        Self::default()
    }

    /// Every supported fuzzy pair.
    pub fn all() -> Self {
        Self {
            z_zh: true,
            c_ch: true,
            s_sh: true,
            l_n: true,
            in_ing: true,
            en_eng: true,
        }
    }

    /// True if no pair is enabled.
    pub fn is_empty(&self) -> bool {
        *self == Self::none()
    }

    /// Parses a comma-separated list such as `z,c,s,l,in,en` or `all`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut cfg = Self::none();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match part {
                "all" => cfg = Self::all(),
                "none" => {}
                "z" | "zh" | "z-zh" => cfg.z_zh = true,
                "c" | "ch" | "c-ch" => cfg.c_ch = true,
                "s" | "sh" | "s-sh" => cfg.s_sh = true,
                "l" | "n" | "l-n" => cfg.l_n = true,
                "in" | "ing" | "in-ing" => cfg.in_ing = true,
                "en" | "eng" | "en-eng" => cfg.en_eng = true,
                other => return Err(format!("unknown fuzzy pair `{other}`")),
            }
        }
        Ok(cfg)
    }

    fn initial_variants(&self, ini: &str) -> Vec<&'static str> {
        let mut out = Vec::new();
        let pairs: [(bool, &'static str, &'static str); 4] = [
            (self.z_zh, "z", "zh"),
            (self.c_ch, "c", "ch"),
            (self.s_sh, "s", "sh"),
            (self.l_n, "l", "n"),
        ];
        for (on, a, b) in pairs {
            if !on {
                continue;
            }
            if ini == a {
                out.push(b);
            } else if ini == b {
                out.push(a);
            }
        }
        out
    }

    fn final_variants(&self, fin: &str) -> Vec<String> {
        let mut out = Vec::new();
        if self.in_ing {
            if fin == "in" {
                out.push("ing".to_owned());
            } else if fin == "ing" {
                out.push("in".to_owned());
            }
        }
        if self.en_eng {
            if fin == "en" {
                out.push("eng".to_owned());
            } else if fin == "eng" {
                out.push("en".to_owned());
            }
        }
        out
    }

    /// Returns the fuzzy alternatives of `syl` (never including `syl` itself).
    pub fn alternatives(&self, syl: SylId) -> Vec<SylId> {
        if self.is_empty() {
            return Vec::new();
        }
        let text = syllable_text(syl);
        let (ini, fin) = split_syllable(text);
        let mut inis: Vec<&str> = vec![ini];
        inis.extend(self.initial_variants(ini));
        let mut fins: Vec<String> = vec![fin.to_owned()];
        fins.extend(self.final_variants(fin));
        let mut out = Vec::new();
        for i in &inis {
            for f in &fins {
                let cand = format!("{i}{f}");
                if let Some(id) = syllable_id(&cand)
                    && id != syl
                    && !out.contains(&id)
                {
                    out.push(id);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alts(cfg: FuzzyConfig, s: &str) -> Vec<&'static str> {
        cfg.alternatives(syllable_id(s).unwrap())
            .into_iter()
            .map(syllable_text)
            .collect()
    }

    #[test]
    fn pairs_expand_both_ways() {
        let all = FuzzyConfig::all();
        assert!(alts(all, "zong").contains(&"zhong"));
        assert!(alts(all, "shi").contains(&"si"));
        assert!(alts(all, "lan").contains(&"nan"));
        assert!(alts(all, "xin").contains(&"xing"));
        assert!(alts(all, "zhen").contains(&"zheng"));
        assert!(alts(all, "zen").contains(&"zheng"));
        assert!(alts(FuzzyConfig::none(), "zong").is_empty());
    }

    #[test]
    fn parse_spec() {
        assert_eq!(FuzzyConfig::parse("all").unwrap(), FuzzyConfig::all());
        let c = FuzzyConfig::parse("z,in").unwrap();
        assert!(c.z_zh && c.in_ing && !c.l_n);
        assert!(FuzzyConfig::parse("q").is_err());
    }
}
