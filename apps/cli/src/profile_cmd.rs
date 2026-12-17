//! `koto profile …`: inspect and manage the personal profile.

use std::path::PathBuf;

use anyhow::{Context, Result, anyhow};
use clap::{Args, Subcommand};
use koto_profile::{Profile, Table};

/// Arguments for `koto profile`.
#[derive(Args)]
pub struct ProfileArgs {
    /// Profile database (default: ~/Library/Application Support/Koto/profile.db).
    #[arg(long, global = true)]
    profile: Option<PathBuf>,
    #[command(subcommand)]
    cmd: ProfileCmd,
}

#[derive(Subcommand)]
enum ProfileCmd {
    /// Row counts per layer.
    Stats,
    /// List learned entries (highest current score first).
    List {
        /// Only one layer: unigrams, bigrams, app, corrections.
        #[arg(long)]
        table: Option<String>,
        /// Maximum rows.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Delete every learned entry mentioning WORD.
    Forget {
        /// Word, key, context or bundle id to forget.
        word: String,
    },
    /// Export all layers as JSON (to FILE or stdout).
    Export {
        /// Output file.
        file: Option<PathBuf>,
    },
    /// Import a JSON export.
    Import {
        /// Input file.
        file: PathBuf,
    },
    /// Delete everything.
    Clear {
        /// Required confirmation.
        #[arg(long)]
        yes: bool,
    },
}

/// Runs a profile subcommand.
pub fn run(a: ProfileArgs) -> Result<()> {
    let path = a.profile.unwrap_or_else(Profile::default_path);
    let mut p = Profile::open(&path).with_context(|| format!("open {}", path.display()))?;
    match a.cmd {
        ProfileCmd::Stats => {
            let s = p.stats()?;
            println!("profile            {}", s.path);
            println!("commits learned    {}", s.commits);
            println!("user_unigrams      {}", s.unigrams);
            println!("user_bigrams       {}", s.bigrams);
            println!("app_word_affinity  {} ({} apps)", s.app_affinity, s.apps);
            println!("user_corrections   {}", s.corrections);
        }
        ProfileCmd::List { table, limit } => {
            let t = match table.as_deref() {
                Some(name) => {
                    Some(Table::parse(name).ok_or_else(|| anyhow!("unknown table {name}"))?)
                }
                None => None,
            };
            for r in p.list(t, limit) {
                println!(
                    "{:<12} {:>7.2} {:>5}x  {}",
                    r.table.sql_name().trim_start_matches("user_"),
                    r.score,
                    r.count,
                    r.entry
                );
            }
        }
        ProfileCmd::Forget { word } => {
            let n = p.forget(&word)?;
            println!("forgot {n} row(s) mentioning {word}");
        }
        ProfileCmd::Export { file } => {
            let json = p.export_json()?;
            match file {
                Some(f) => {
                    std::fs::write(&f, json).with_context(|| format!("write {}", f.display()))?
                }
                None => println!("{json}"),
            }
        }
        ProfileCmd::Import { file } => {
            let json = std::fs::read_to_string(&file)
                .with_context(|| format!("read {}", file.display()))?;
            let n = p.import_json(&json)?;
            println!("imported {n} row(s)");
        }
        ProfileCmd::Clear { yes } => {
            if !yes {
                return Err(anyhow!("refusing to clear without --yes"));
            }
            p.clear()?;
            println!("profile cleared");
        }
    }
    Ok(())
}
