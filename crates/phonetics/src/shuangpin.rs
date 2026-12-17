//! Shuangpin (双拼) schemes: Xiaohe (小鹤), Ziranma (自然码) and Microsoft (微软).

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::syllable::{
    SYLLABLES, SylId, split_syllable, syllables_with_initial, syllables_with_prefix,
};

/// Supported Shuangpin layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShuangpinScheme {
    /// 小鹤双拼
    Xiaohe,
    /// 自然码
    Ziranma,
    /// 微软双拼
    Microsoft,
}

impl ShuangpinScheme {
    /// All schemes.
    pub const ALL: [ShuangpinScheme; 3] = [Self::Xiaohe, Self::Ziranma, Self::Microsoft];

    /// Stable short name (`xiaohe`, `ziranma`, `microsoft`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Xiaohe => "xiaohe",
            Self::Ziranma => "ziranma",
            Self::Microsoft => "microsoft",
        }
    }

    /// Parses a scheme name (also accepts `flypy`, `zrm`, `mspy`, `ms`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "xiaohe" | "flypy" | "xh" => Some(Self::Xiaohe),
            "ziranma" | "zrm" => Some(Self::Ziranma),
            "microsoft" | "mspy" | "ms" => Some(Self::Microsoft),
            _ => None,
        }
    }

    fn final_keys(self) -> &'static [(&'static str, u8)] {
        match self {
            Self::Xiaohe => &[
                ("iu", b'q'),
                ("ei", b'w'),
                ("e", b'e'),
                ("uan", b'r'),
                ("ue", b't'),
                ("ve", b't'),
                ("un", b'y'),
                ("u", b'u'),
                ("i", b'i'),
                ("uo", b'o'),
                ("o", b'o'),
                ("ie", b'p'),
                ("a", b'a'),
                ("ong", b's'),
                ("iong", b's'),
                ("ai", b'd'),
                ("en", b'f'),
                ("eng", b'g'),
                ("ang", b'h'),
                ("an", b'j'),
                ("ing", b'k'),
                ("uai", b'k'),
                ("iang", b'l'),
                ("uang", b'l'),
                ("ou", b'z'),
                ("ia", b'x'),
                ("ua", b'x'),
                ("ao", b'c'),
                ("ui", b'v'),
                ("v", b'v'),
                ("in", b'b'),
                ("iao", b'n'),
                ("ian", b'm'),
            ],
            Self::Ziranma => &[
                ("iu", b'q'),
                ("ia", b'w'),
                ("ua", b'w'),
                ("e", b'e'),
                ("uan", b'r'),
                ("ue", b't'),
                ("ve", b't'),
                ("ing", b'y'),
                ("uai", b'y'),
                ("u", b'u'),
                ("i", b'i'),
                ("uo", b'o'),
                ("o", b'o'),
                ("un", b'p'),
                ("a", b'a'),
                ("ong", b's'),
                ("iong", b's'),
                ("iang", b'd'),
                ("uang", b'd'),
                ("en", b'f'),
                ("eng", b'g'),
                ("ang", b'h'),
                ("an", b'j'),
                ("ao", b'k'),
                ("ai", b'l'),
                ("ei", b'z'),
                ("ie", b'x'),
                ("iao", b'c'),
                ("ui", b'v'),
                ("v", b'v'),
                ("ou", b'b'),
                ("in", b'n'),
                ("ian", b'm'),
            ],
            Self::Microsoft => &[
                ("iu", b'q'),
                ("ia", b'w'),
                ("ua", b'w'),
                ("e", b'e'),
                ("uan", b'r'),
                ("er", b'r'),
                ("ue", b't'),
                ("uai", b'y'),
                ("v", b'y'),
                ("u", b'u'),
                ("i", b'i'),
                ("uo", b'o'),
                ("o", b'o'),
                ("un", b'p'),
                ("a", b'a'),
                ("ong", b's'),
                ("iong", b's'),
                ("iang", b'd'),
                ("uang", b'd'),
                ("en", b'f'),
                ("eng", b'g'),
                ("ang", b'h'),
                ("an", b'j'),
                ("ao", b'k'),
                ("ai", b'l'),
                ("ing", b';'),
                ("ei", b'z'),
                ("ie", b'x'),
                ("iao", b'c'),
                ("ui", b'v'),
                ("ve", b'v'),
                ("ou", b'b'),
                ("in", b'n'),
                ("ian", b'm'),
            ],
        }
    }

    fn final_key(self, fin: &str) -> Option<u8> {
        self.final_keys()
            .iter()
            .find(|(f, _)| *f == fin)
            .map(|(_, k)| *k)
    }

    /// Encodes a full syllable as its two-key Shuangpin code.
    pub fn encode(self, syllable: &str) -> Option<[u8; 2]> {
        let (ini, fin) = split_syllable(syllable);
        if ini.is_empty() {
            let fb = fin.as_bytes();
            return match self {
                Self::Microsoft => Some([b'o', self.final_key(fin)?]),
                _ => match fb.len() {
                    1 => Some([fb[0], fb[0]]),
                    2 => Some([fb[0], fb[1]]),
                    _ => Some([fb[0], self.final_key(fin)?]),
                },
            };
        }
        let ik = match ini {
            "zh" => b'v',
            "ch" => b'i',
            "sh" => b'u',
            other => other.as_bytes()[0],
        };
        Some([ik, self.final_key(fin)?])
    }

    fn table(self) -> &'static HashMap<[u8; 2], Vec<SylId>> {
        static TABLES: OnceLock<Vec<HashMap<[u8; 2], Vec<SylId>>>> = OnceLock::new();
        let all = TABLES.get_or_init(|| {
            Self::ALL
                .iter()
                .map(|scheme| {
                    let mut map: HashMap<[u8; 2], Vec<SylId>> = HashMap::new();
                    for (id, s) in SYLLABLES.iter().enumerate() {
                        if let Some(code) = scheme.encode(s) {
                            map.entry(code).or_default().push(id as SylId);
                        }
                    }
                    map
                })
                .collect()
        });
        let idx = Self::ALL.iter().position(|s| *s == self).unwrap_or(0);
        &all[idx]
    }

    /// Decodes a two-key code into the syllables it spells (usually exactly one).
    pub fn decode_pair(self, a: u8, b: u8) -> &'static [SylId] {
        self.table().get(&[a, b]).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Decodes a single trailing key into the syllables it may start (an unfinished syllable).
    pub fn decode_single(self, key: u8) -> Vec<SylId> {
        match key {
            b'v' => syllables_with_initial("zh").to_vec(),
            b'i' => syllables_with_initial("ch").to_vec(),
            b'u' => syllables_with_initial("sh").to_vec(),
            b'a' | b'e' | b'o' => {
                if self == Self::Microsoft && key == b'o' {
                    syllables_with_initial("").to_vec()
                } else {
                    syllables_with_prefix(std::str::from_utf8(&[key]).unwrap_or(""))
                        .into_iter()
                        .filter(|&s| {
                            crate::syllable::initial_of(crate::syllable::syllable_text(s))
                                .is_empty()
                        })
                        .collect()
                }
            }
            k if k.is_ascii_lowercase() => {
                let s = [k];
                syllables_with_initial(std::str::from_utf8(&s).unwrap_or("")).to_vec()
            }
            _ => Vec::new(),
        }
    }

    /// Converts Shuangpin keys into space-separated full Pinyin (for display and debugging).
    pub fn to_full_pinyin(self, keys: &str) -> Option<String> {
        let b = keys.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < b.len() {
            let syls = self.decode_pair(b[i], b[i + 1]);
            out.push(crate::syllable::syllable_text(*syls.first()?));
            i += 2;
        }
        Some(out.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(s: ShuangpinScheme, syl: &str) -> String {
        String::from_utf8(s.encode(syl).unwrap().to_vec()).unwrap()
    }

    #[test]
    fn every_syllable_encodes_in_every_scheme() {
        for scheme in ShuangpinScheme::ALL {
            for s in SYLLABLES {
                assert!(scheme.encode(s).is_some(), "{scheme:?} cannot encode {s}");
            }
        }
    }

    #[test]
    fn known_codes() {
        use ShuangpinScheme::*;
        assert_eq!(enc(Xiaohe, "hao"), "hc");
        assert_eq!(enc(Xiaohe, "zhong"), "vs");
        assert_eq!(enc(Xiaohe, "guo"), "go");
        assert_eq!(enc(Xiaohe, "ang"), "ah");
        assert_eq!(enc(Ziranma, "hao"), "hk");
        assert_eq!(enc(Ziranma, "xing"), "xy");
        assert_eq!(enc(Microsoft, "xing"), "x;");
        assert_eq!(enc(Microsoft, "an"), "oj");
        assert_eq!(enc(Microsoft, "er"), "or");
        assert_eq!(
            Xiaohe.to_full_pinyin("nihcvsgo").unwrap(),
            "ni hao zhong guo"
        );
    }

    #[test]
    fn codes_are_unambiguous() {
        for scheme in ShuangpinScheme::ALL {
            for (code, syls) in scheme.table() {
                assert_eq!(syls.len(), 1, "{scheme:?} code {code:?} is ambiguous");
            }
        }
    }
}
