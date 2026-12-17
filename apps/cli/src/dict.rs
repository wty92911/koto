//! `koto dict-build`: regenerate `crates/lexicon/data/*.tsv.gz` from upstream open data.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use koto_lexicon::builder;

/// Arguments for `koto dict-build`.
#[derive(Args)]
pub struct DictArgs {
    /// jieba `dict.txt` (MIT).
    #[arg(long)]
    jieba: PathBuf,
    /// phrase-pinyin-data `large_pinyin.txt` (MIT).
    #[arg(long)]
    phrases: PathBuf,
    /// pinyin-data `pinyin.txt` (MIT).
    #[arg(long)]
    chars: PathBuf,
    /// HanLP `CoreNatureDictionary.ngram.txt` (Apache-2.0).
    #[arg(long)]
    bigrams: PathBuf,
    /// Output directory (normally `crates/lexicon/data`).
    #[arg(long, default_value = "crates/lexicon/data")]
    out_dir: PathBuf,
    /// Minimum bigram count.
    #[arg(long, default_value_t = 5)]
    min_bigram_count: u64,
    /// Minimum bigram bonus (nats).
    #[arg(long, default_value_t = 1.0)]
    min_bigram_bonus: f64,
}

fn write_gz(path: &PathBuf, text: &str) -> Result<()> {
    let f = std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::best());
    gz.write_all(text.as_bytes())?;
    gz.finish()?;
    Ok(())
}

fn read(path: &PathBuf) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))
}

/// Runs the builder.
pub fn run(a: DictArgs) -> Result<()> {
    let jieba = builder::parse_jieba(&read(&a.jieba)?);
    let phrases = builder::parse_phrase_readings(&read(&a.phrases)?);
    let chars = builder::parse_char_readings(&read(&a.chars)?);
    let (tsv, stats) = builder::build_zh_table(&jieba, &phrases, &chars, Default::default());
    eprintln!(
        "zh_base: {} char readings, {} jieba words, {} extra phrases ({} skipped)",
        stats.chars, stats.words, stats.extra_phrases, stats.skipped
    );
    let vocab: HashSet<String> = tsv
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split('\t').next())
        .map(str::to_owned)
        .collect();
    write_gz(&a.out_dir.join("zh_base.tsv.gz"), &tsv)?;
    let (bi, bstats) = builder::build_bigram_table(
        &read(&a.bigrams)?,
        &jieba,
        &vocab,
        a.min_bigram_count,
        a.min_bigram_bonus,
    );
    eprintln!("zh_bigram: kept {} of {} pairs", bstats.kept, bstats.read);
    write_gz(&a.out_dir.join("zh_bigram.tsv.gz"), &bi)?;
    Ok(())
}
