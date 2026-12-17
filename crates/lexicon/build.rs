//! Compiles `data/zh_base.tsv.gz` (+ `data/zh_bigram.tsv.gz`) into a compact little-endian binary
//! that the crate embeds with `include_bytes!` and reads in place (no parsing at startup).
//!
//! Layout (all integers little-endian):
//! ```text
//! magic    b"KOTOLEX2"
//! u32      entry count
//! u32      key pool length (in u16 syllable ids)
//! u32      unique word count
//! u32      word pool length (bytes)
//! u32      bigram table bits (capacity = 1 << bits, 0 = no table)
//! entry    [key_off u32][word_id u32][key_len u8][pad u8][cost_milli u16]   × entry count
//! word     [word_off u32][word_len u32]                                     × word count
//! u16      key pool
//! u8       word pool (UTF-8, unique words in sorted order → word ids are sortable)
//! u64      bigram keys  (prev_id << 32 | next_id, u64::MAX = empty)          × capacity
//! u8       bigram bonus (nats / 25)                                          × capacity
//! ```
//! Entries are sorted by syllable-id key, then by cost, so a key prefix is a contiguous range.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use koto_phonetics::syllable_id;

fn read_gz(path: &Path) -> String {
    println!("cargo:rerun-if-changed={}", path.display());
    let file = std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("missing data {}: {e}", path.display()));
    let mut text = String::new();
    flate2::read::GzDecoder::new(file)
        .read_to_string(&mut text)
        .unwrap_or_else(|e| panic!("decompress {}: {e}", path.display()));
    text
}

/// Hash shared with `src/zh.rs`.
fn slot(key: u64, bits: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let base = read_gz(&manifest.join("data/zh_base.tsv.gz"));
    let bigram_path = manifest.join("data/zh_bigram.tsv.gz");
    let bigrams = if bigram_path.exists() {
        read_gz(&bigram_path)
    } else {
        String::new()
    };

    let mut rows: Vec<(Vec<u16>, &str, u64)> = Vec::new();
    let mut total: u64 = 0;
    for line in base.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let mut it = line.split('\t');
        let (Some(word), Some(py), Some(freq)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let Ok(freq) = freq.parse::<u64>() else {
            continue;
        };
        let key: Option<Vec<u16>> = py.split(' ').map(syllable_id).collect();
        let Some(key) = key else { continue };
        if key.is_empty() || key.len() > 255 {
            continue;
        }
        total += freq;
        rows.push((key, word, freq));
    }

    let mut words: Vec<&str> = rows.iter().map(|r| r.1).collect();
    words.sort_unstable();
    words.dedup();
    let word_id: HashMap<&str, u32> = words
        .iter()
        .enumerate()
        .map(|(i, w)| (*w, i as u32))
        .collect();

    let total = total as f64;
    let mut entries: Vec<(Vec<u16>, u32, u16)> = rows
        .iter()
        .map(|(k, w, f)| {
            let cost = (total / *f as f64).ln();
            (
                k.clone(),
                word_id[w],
                (cost * 1000.0).round().clamp(0.0, 65535.0) as u16,
            )
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.cmp(&b.2)).then(a.1.cmp(&b.1)));

    let mut key_pool: Vec<u16> = Vec::new();
    let mut table: Vec<u8> = Vec::with_capacity(entries.len() * 12);
    for (key, wid, cost) in &entries {
        table.extend_from_slice(&(key_pool.len() as u32).to_le_bytes());
        table.extend_from_slice(&wid.to_le_bytes());
        table.push(key.len() as u8);
        table.push(0);
        table.extend_from_slice(&cost.to_le_bytes());
        key_pool.extend_from_slice(key);
    }
    let mut word_table: Vec<u8> = Vec::with_capacity(words.len() * 8);
    let mut word_pool: Vec<u8> = Vec::new();
    for w in &words {
        word_table.extend_from_slice(&(word_pool.len() as u32).to_le_bytes());
        word_table.extend_from_slice(&(w.len() as u32).to_le_bytes());
        word_pool.extend_from_slice(w.as_bytes());
    }

    // Bigram open-addressing table.
    let mut pairs: Vec<(u64, u8)> = Vec::new();
    for line in bigrams.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let mut it = line.split('\t');
        let (Some(a), Some(b), Some(q)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let (Some(&ia), Some(&ib), Ok(q)) = (word_id.get(a), word_id.get(b), q.parse::<u32>())
        else {
            continue;
        };
        let bonus = ((q as f64 / 100.0) * 25.0).round().clamp(1.0, 255.0) as u8;
        pairs.push((((ia as u64) << 32) | ib as u64, bonus));
    }
    let bits = if pairs.is_empty() {
        0
    } else {
        let mut bits = 1u32;
        while (1usize << bits) < pairs.len() * 3 / 2 + 1 {
            bits += 1;
        }
        bits
    };
    let cap = if bits == 0 { 0 } else { 1usize << bits };
    let mut keys = vec![u64::MAX; cap];
    let mut vals = vec![0u8; cap];
    for (k, v) in pairs {
        let mut i = slot(k, bits);
        while keys[i] != u64::MAX && keys[i] != k {
            i = (i + 1) & (cap - 1);
        }
        keys[i] = k;
        vals[i] = vals[i].max(v);
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"KOTOLEX2");
    for v in [
        entries.len() as u32,
        key_pool.len() as u32,
        words.len() as u32,
        word_pool.len() as u32,
        bits,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&table);
    out.extend_from_slice(&word_table);
    for k in &key_pool {
        out.extend_from_slice(&k.to_le_bytes());
    }
    out.extend_from_slice(&word_pool);
    for k in &keys {
        out.extend_from_slice(&k.to_le_bytes());
    }
    out.extend_from_slice(&vals);

    let dest = PathBuf::from(std::env::var("OUT_DIR").expect("out dir")).join("zh_base.bin");
    std::fs::write(&dest, out).expect("write zh_base.bin");
}
