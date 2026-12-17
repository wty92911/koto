//! The Mandarin Pinyin syllable inventory (toneless, `ü` written as `v`).

use std::collections::HashMap;
use std::sync::OnceLock;

/// Dense syllable identifier: an index into [`SYLLABLES`].
pub type SylId = u16;

/// Every toneless Pinyin syllable accepted by Koto, in alphabetical order.
///
/// Interjection-only nasal syllables (`m`, `n`, `ng`, `hm`, `hng`) are deliberately excluded:
/// they would collide with Jianpin initials and add noise without helping daily typing.
pub static SYLLABLES: &[&str] = &[
    "a", "ai", "an", "ang", "ao", //
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin",
    "bing", "bo", "bu", //
    "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao",
    "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang",
    "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo", //
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao",
    "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo", //
    "e", "ei", "en", "eng", "er", //
    "fa", "fan", "fang", "fei", "fen", "feng", "fiao", "fo", "fou", "fu", //
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua",
    "guai", "guan", "guang", "gui", "gun", "guo", //
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua",
    "huai", "huan", "huang", "hui", "hun", "huo", //
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan",
    "jue", "jun", //
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua",
    "kuai", "kuan", "kuang", "kui", "kun", "kuo", //
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao",
    "lie", "lin", "ling", "liu", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve", //
    "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie",
    "min", "ming", "miu", "mo", "mou", "mu", //
    "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao",
    "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nun", "nuo", "nv", "nve", //
    "o", "ou", //
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin",
    "ping", "po", "pou", "pu", //
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan",
    "que", "qun", //
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui",
    "run", "ruo", //
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao",
    "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang",
    "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo", //
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting",
    "tong", "tou", "tu", "tuan", "tui", "tun", "tuo", //
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu", //
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan",
    "xue", "xun", //
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan",
    "yue", "yun", //
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang",
    "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai",
    "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun",
    "zuo",
];

/// Longest syllable length in bytes (`zhuang`, `chuang`, `shuang`).
pub const MAX_SYLLABLE_LEN: usize = 6;

/// Pinyin initials, two-letter digraphs first so greedy matching prefers them.
pub static INITIALS: &[&str] = &[
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r",
    "z", "c", "s", "y", "w",
];

struct Tables {
    by_text: HashMap<&'static str, SylId>,
    by_initial: HashMap<&'static str, Vec<SylId>>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut by_text = HashMap::with_capacity(SYLLABLES.len() * 2);
        let mut by_initial: HashMap<&'static str, Vec<SylId>> = HashMap::new();
        for (id, s) in SYLLABLES.iter().enumerate() {
            let id = id as SylId;
            by_text.insert(*s, id);
            by_initial.entry(initial_of(s)).or_default().push(id);
        }
        // Common spellings of `ü` finals after l/n.
        by_text.insert("lue", by_text["lve"]);
        by_text.insert("nue", by_text["nve"]);
        Tables {
            by_text,
            by_initial,
        }
    })
}

/// Looks up a syllable (accepting `lue`/`nue` as aliases of `lve`/`nve`).
pub fn syllable_id(text: &str) -> Option<SylId> {
    tables().by_text.get(text).copied()
}

/// Returns the canonical text of a syllable id.
pub fn syllable_text(id: SylId) -> &'static str {
    SYLLABLES[id as usize]
}

/// Number of syllables in the inventory.
pub fn syllable_count() -> usize {
    SYLLABLES.len()
}

/// Returns the initial of a syllable (`""` for zero-initial syllables such as `an`).
pub fn initial_of(syllable: &str) -> &'static str {
    for ini in INITIALS {
        if syllable.starts_with(ini) {
            return ini;
        }
    }
    ""
}

/// Splits a syllable into `(initial, final)`.
pub fn split_syllable(syllable: &str) -> (&'static str, &str) {
    let ini = initial_of(syllable);
    (ini, &syllable[ini.len()..])
}

/// Returns the initial matched at the start of `input`, preferring digraphs.
pub fn leading_initial(input: &str) -> Option<&'static str> {
    INITIALS.iter().copied().find(|ini| input.starts_with(ini))
}

/// All syllables starting with the given initial (e.g. `zh` → `zha`, `zhai`, …).
pub fn syllables_with_initial(initial: &str) -> &'static [SylId] {
    tables()
        .by_initial
        .get(initial)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// All syllables having `prefix` as a proper or improper prefix.
pub fn syllables_with_prefix(prefix: &str) -> Vec<SylId> {
    SYLLABLES
        .iter()
        .enumerate()
        .filter(|(_, s)| s.starts_with(prefix))
        .map(|(i, _)| i as SylId)
        .collect()
}

/// Returns true if `prefix` begins at least one syllable.
pub fn is_syllable_prefix(prefix: &str) -> bool {
    SYLLABLES.iter().any(|s| s.starts_with(prefix))
}

/// Converts tone-marked Pinyin (`lǚ`, `xiàn`, `nǚ`) into Koto's toneless form (`lv`, `xian`).
pub fn strip_tones(pinyin: &str) -> String {
    let mut out = String::with_capacity(pinyin.len());
    for ch in pinyin.chars() {
        let mapped = match ch {
            'ā' | 'á' | 'ǎ' | 'à' => 'a',
            'ē' | 'é' | 'ě' | 'è' | 'ê' | 'ế' | 'ề' => 'e',
            'ī' | 'í' | 'ǐ' | 'ì' => 'i',
            'ō' | 'ó' | 'ǒ' | 'ò' => 'o',
            'ū' | 'ú' | 'ǔ' | 'ù' => 'u',
            'ü' | 'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' => 'v',
            'ḿ' => 'm',
            'ń' | 'ň' | 'ǹ' => 'n',
            '\u{0304}' | '\u{0301}' | '\u{030C}' | '\u{0300}' => continue,
            c => c.to_ascii_lowercase(),
        };
        out.push(mapped);
    }
    out
}

/// Greedy-free full-syllable check: returns the minimum number of complete syllables that spell
/// `text` exactly, or `None` when `text` cannot be spelled with whole syllables.
pub fn min_full_syllables(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n == 0 || !bytes.iter().all(u8::is_ascii_lowercase) {
        return None;
    }
    let mut best = vec![usize::MAX; n + 1];
    best[0] = 0;
    for i in 0..n {
        if best[i] == usize::MAX {
            continue;
        }
        for len in 1..=MAX_SYLLABLE_LEN.min(n - i) {
            if syllable_id(&text[i..i + len]).is_some() {
                best[i + len] = best[i + len].min(best[i] + 1);
            }
        }
    }
    (best[n] != usize::MAX).then_some(best[n])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_is_sorted_and_unique() {
        let mut sorted = SYLLABLES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), SYLLABLES.len());
        assert_eq!(sorted, SYLLABLES);
        assert!(SYLLABLES.len() > 400);
        assert!(SYLLABLES.iter().all(|s| s.len() <= MAX_SYLLABLE_LEN));
    }

    #[test]
    fn lookup_and_split() {
        assert!(syllable_id("zhuang").is_some());
        assert!(syllable_id("lue").is_some());
        assert_eq!(syllable_id("lue"), syllable_id("lve"));
        assert!(syllable_id("zhuangg").is_none());
        assert_eq!(split_syllable("zhuang"), ("zh", "uang"));
        assert_eq!(split_syllable("ang"), ("", "ang"));
        assert!(syllables_with_initial("zh").len() > 15);
        assert!(syllables_with_initial("s").iter().all(|&s| {
            let t = syllable_text(s);
            t.starts_with('s') && !t.starts_with("sh")
        }));
    }

    #[test]
    fn tone_stripping() {
        assert_eq!(strip_tones("lǚ"), "lv");
        assert_eq!(strip_tones("nüè"), "nve");
        assert_eq!(strip_tones("xiàn zài"), "xian zai");
    }

    #[test]
    fn full_syllable_spelling() {
        assert_eq!(min_full_syllables("demo"), Some(2));
        assert_eq!(min_full_syllables("ai"), Some(1));
        assert_eq!(min_full_syllables("review"), None);
        assert_eq!(min_full_syllables("rust"), None);
    }
}
