//! Zero-copy reader for the compiled Chinese lexicon and word-bigram table.

use std::ops::Range;
use std::sync::OnceLock;

use koto_phonetics::SylId;

static BLOB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/zh_base.bin"));

const HEADER: usize = 28;
const ENTRY: usize = 12;
const WORD: usize = 8;

/// Identifier of a unique Chinese word (shared by all its readings).
pub type WordId = u32;

/// A Chinese lexicon entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhEntry<'a> {
    /// Entry index (stable for one build).
    pub index: u32,
    /// Unique word id (for bigrams).
    pub word_id: WordId,
    /// The word.
    pub word: &'a str,
    /// Negative natural-log unigram probability.
    pub cost: f32,
}

/// The base Chinese lexicon, read in place from the embedded binary.
#[derive(Debug)]
pub struct ZhLexicon {
    blob: &'static [u8],
    count: u32,
    words: u32,
    table_at: usize,
    keys_at: usize,
    pool_at: usize,
    bigram_bits: u32,
    bigram_keys_at: usize,
    bigram_vals_at: usize,
    /// `first[s]` = entries whose first syllable is `s`.
    first: Vec<Range<u32>>,
}

#[inline]
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

#[inline]
fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline]
fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(a)
}

#[inline]
fn bigram_slot(key: u64, bits: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize
}

impl ZhLexicon {
    /// The lexicon compiled into this binary.
    pub fn embedded() -> &'static ZhLexicon {
        static LEX: OnceLock<ZhLexicon> = OnceLock::new();
        LEX.get_or_init(|| ZhLexicon::from_blob(BLOB).expect("embedded lexicon is valid"))
    }

    fn from_blob(blob: &'static [u8]) -> Option<Self> {
        if blob.len() < HEADER || &blob[..8] != b"KOTOLEX2" {
            return None;
        }
        let count = u32_at(blob, 8);
        let key_len = u32_at(blob, 12) as usize;
        let words = u32_at(blob, 16);
        let pool_len = u32_at(blob, 20) as usize;
        let bigram_bits = u32_at(blob, 24);
        let table_at = HEADER + count as usize * ENTRY;
        let keys_at = table_at + words as usize * WORD;
        let pool_at = keys_at + key_len * 2;
        let bigram_keys_at = pool_at + pool_len;
        let cap = if bigram_bits == 0 {
            0
        } else {
            1usize << bigram_bits
        };
        let bigram_vals_at = bigram_keys_at + cap * 8;
        if bigram_vals_at + cap != blob.len() {
            return None;
        }
        let mut lex = Self {
            blob,
            count,
            words,
            table_at,
            keys_at,
            pool_at,
            bigram_bits,
            bigram_keys_at,
            bigram_vals_at,
            first: Vec::new(),
        };
        let mut first = vec![0..0; koto_phonetics::syllable_count()];
        let mut i = 0;
        while i < count {
            let s = lex.key_at(i, 0);
            let r = lex.narrow(i..count, 0, s);
            if let Some(slot) = first.get_mut(s as usize) {
                *slot = r.clone();
            }
            i = r.end.max(i + 1);
        }
        lex.first = first;
        Some(lex)
    }

    /// Number of entries (word × reading).
    pub fn len(&self) -> usize {
        self.count as usize
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Number of unique words.
    pub fn word_count(&self) -> usize {
        self.words as usize
    }

    /// Number of bigram slots in use (for statistics).
    pub fn bigram_count(&self) -> usize {
        if self.bigram_bits == 0 {
            return 0;
        }
        let cap = 1usize << self.bigram_bits;
        (0..cap)
            .filter(|&i| u64_at(self.blob, self.bigram_keys_at + i * 8) != u64::MAX)
            .count()
    }

    /// Range covering every entry (the empty key prefix).
    pub fn root(&self) -> Range<u32> {
        0..self.count
    }

    /// Entries whose first syllable is `syl` (O(1)).
    pub fn first_syllable(&self, syl: SylId) -> Range<u32> {
        self.first.get(syl as usize).cloned().unwrap_or(0..0)
    }

    #[inline]
    fn rec(&self, i: u32) -> usize {
        HEADER + i as usize * ENTRY
    }

    /// Syllable count of entry `i`.
    #[inline]
    pub fn key_len(&self, i: u32) -> usize {
        self.blob[self.rec(i) + 8] as usize
    }

    /// Syllable `d` of entry `i`'s key (caller guarantees `d < key_len`).
    #[inline]
    pub fn key_at(&self, i: u32, d: usize) -> SylId {
        let off = u32_at(self.blob, self.rec(i)) as usize;
        u16_at(self.blob, self.keys_at + (off + d) * 2)
    }

    /// The full key of entry `i`.
    pub fn key(&self, i: u32) -> Vec<SylId> {
        (0..self.key_len(i)).map(|d| self.key_at(i, d)).collect()
    }

    /// Cost of entry `i` without decoding its word.
    #[inline]
    pub fn cost(&self, i: u32) -> f32 {
        u16_at(self.blob, self.rec(i) + 10) as f32 / 1000.0
    }

    /// Word id of entry `i`.
    #[inline]
    pub fn word_id(&self, i: u32) -> WordId {
        u32_at(self.blob, self.rec(i) + 4)
    }

    /// Text of a word id.
    pub fn word(&self, id: WordId) -> &'static str {
        let at = self.table_at + id as usize * WORD;
        let off = u32_at(self.blob, at) as usize;
        let len = u32_at(self.blob, at + 4) as usize;
        let blob: &'static [u8] = self.blob;
        std::str::from_utf8(&blob[self.pool_at + off..self.pool_at + off + len]).unwrap_or("")
    }

    /// Looks up the id of a word by its text (binary search over the sorted word pool).
    pub fn find_word_id(&self, word: &str) -> Option<WordId> {
        let (mut lo, mut hi) = (0u32, self.words);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.word(mid).cmp(word) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// Entry `i`.
    pub fn entry(&self, i: u32) -> ZhEntry<'static> {
        let id = self.word_id(i);
        ZhEntry {
            index: i,
            word_id: id,
            word: self.word(id),
            cost: self.cost(i),
        }
    }

    /// Bigram log-likelihood bonus (nats, ≥ 0) for `prev → next`.
    #[inline]
    pub fn bigram_bonus(&self, prev: WordId, next: WordId) -> f32 {
        if self.bigram_bits == 0 {
            return 0.0;
        }
        let key = ((prev as u64) << 32) | next as u64;
        let mask = (1usize << self.bigram_bits) - 1;
        let mut i = bigram_slot(key, self.bigram_bits);
        loop {
            let k = u64_at(self.blob, self.bigram_keys_at + i * 8);
            if k == key {
                return self.blob[self.bigram_vals_at + i] as f32 / 25.0;
            }
            if k == u64::MAX {
                return 0.0;
            }
            i = (i + 1) & mask;
        }
    }

    fn partition(&self, r: Range<u32>, pred: impl Fn(u32) -> bool) -> u32 {
        let (mut lo, mut hi) = (r.start, r.end);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(mid) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Given `r` whose keys all share a prefix of length `depth`, returns the sub-range whose
    /// syllable at `depth` equals `syl`.
    pub fn narrow(&self, r: Range<u32>, depth: usize, syl: SylId) -> Range<u32> {
        let key = |i: u32| -> i32 {
            if self.key_len(i) <= depth {
                -1
            } else {
                self.key_at(i, depth) as i32
            }
        };
        let target = syl as i32;
        let lo = self.partition(r.clone(), |i| key(i) < target);
        let hi = self.partition(lo..r.end, |i| key(i) <= target);
        lo..hi
    }

    /// Entries of `r` whose key length is exactly `depth` (the complete words of that prefix),
    /// already sorted by ascending cost.
    pub fn complete(&self, r: Range<u32>, depth: usize) -> Range<u32> {
        let end = self.partition(r.clone(), |i| self.key_len(i) <= depth);
        r.start..end
    }

    /// All words spelled exactly by `key`, cheapest first.
    pub fn lookup(&self, key: &[SylId]) -> Vec<ZhEntry<'static>> {
        let mut r = self.root();
        for (d, &s) in key.iter().enumerate() {
            r = self.narrow(r, d, s);
            if r.is_empty() {
                return Vec::new();
            }
        }
        self.complete(r, key.len()).map(|i| self.entry(i)).collect()
    }

    /// Lowest-cost entry for `word` under any reading (linear scan; tooling and tests only).
    pub fn find_word(&self, word: &str) -> Option<ZhEntry<'static>> {
        let id = self.find_word_id(word)?;
        (0..self.count)
            .filter(|&i| self.word_id(i) == id)
            .map(|i| self.entry(i))
            .min_by(|a, b| a.cost.total_cmp(&b.cost))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use koto_phonetics::syllable_id;

    fn key(s: &str) -> Vec<SylId> {
        s.split(' ').map(|x| syllable_id(x).unwrap()).collect()
    }

    #[test]
    fn real_sized_lexicon() {
        let lex = ZhLexicon::embedded();
        assert!(
            lex.len() > 200_000,
            "lexicon has only {} entries",
            lex.len()
        );
        assert!(lex.word_count() > 150_000);
    }

    #[test]
    fn lookups() {
        let lex = ZhLexicon::embedded();
        let words: Vec<_> = lex
            .lookup(&key("wei shen me"))
            .iter()
            .map(|e| e.word)
            .collect();
        assert_eq!(words.first(), Some(&"为什么"));
        let words: Vec<_> = lex
            .lookup(&key("yin hang"))
            .iter()
            .map(|e| e.word)
            .collect();
        assert!(words.contains(&"银行"));
        let shi = lex.lookup(&key("shi"));
        assert!(shi.len() > 50);
        assert!(shi.windows(2).all(|w| w[0].cost <= w[1].cost));
    }

    #[test]
    fn word_ids_and_bigrams() {
        let lex = ZhLexicon::embedded();
        let zhe = lex.find_word_id("这").unwrap();
        let shi = lex.find_word_id("是").unwrap();
        assert_eq!(lex.word(zhe), "这");
        assert!(lex.bigram_bonus(zhe, shi) > 1.0);
        assert_eq!(lex.bigram_bonus(shi, shi), 0.0);
    }
}
