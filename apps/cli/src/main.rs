//! `koto` — command-line front end for the Koto engine.

mod bench;
mod dict;
mod profile_cmd;
mod repl;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use clap::{Args, Parser, Subcommand};
use koto_core::{DecodeContext, Engine, EngineConfig, Profile};
use koto_phonetics::{FuzzyConfig, Scheme};

#[derive(Parser)]
#[command(
    name = "koto",
    version,
    about = "Koto: offline bilingual Pinyin IME engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert key strings into ranked candidates.
    Decode(DecodeArgs),
    /// Interactive session (type keys, pick candidates, watch it learn).
    Repl(EngineArgs),
    /// Inspect and manage the personal profile.
    Profile(profile_cmd::ProfileArgs),
    /// Run the accuracy / latency / personalization benchmark.
    Bench(bench::BenchArgs),
    /// Rebuild the base Chinese lexicon data from upstream open sources.
    DictBuild(dict::DictArgs),
}

/// Engine options shared by several subcommands.
#[derive(Args, Clone, Debug)]
pub struct EngineArgs {
    /// Input scheme: full, xiaohe, ziranma, microsoft.
    #[arg(long, default_value = "full")]
    scheme: String,
    /// Fuzzy pairs: all, none, or a list like `z,c,s,l,in,en`.
    #[arg(long, default_value = "none")]
    fuzzy: String,
    /// Enable bounded QWERTY typo tolerance.
    #[arg(long)]
    typo: bool,
    /// Disable Pangu spacing between CJK and Latin text.
    #[arg(long)]
    no_pangu: bool,
    /// Profile database (default: ~/Library/Application Support/Koto/profile.db).
    #[arg(long)]
    profile: Option<PathBuf>,
    /// Do not load or update any profile.
    #[arg(long)]
    no_profile: bool,
    /// Do not learn from this run (read-only profile).
    #[arg(long)]
    no_learn: bool,
    /// Host application bundle id (per-app style).
    #[arg(long)]
    bundle_id: Option<String>,
    /// Enable local neural beam search using the default model in
    /// `~/Library/Application Support/Koto/models/` (requires `--features neural-candle`).
    #[arg(long)]
    neural: bool,
    /// GGUF model for the neural engine (requires `--features neural-candle`).
    #[arg(long)]
    model: Option<PathBuf>,
    /// tokenizer.json for the neural engine.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
}

impl EngineArgs {
    fn config(&self) -> Result<EngineConfig> {
        let mut c = EngineConfig::default();
        c.decoder.scheme =
            Scheme::parse(&self.scheme).ok_or_else(|| anyhow!("unknown scheme {}", self.scheme))?;
        c.decoder.fuzzy = FuzzyConfig::parse(&self.fuzzy).map_err(|e| anyhow!(e))?;
        c.decoder.typo = self.typo;
        c.decoder.pangu = !self.no_pangu;
        c.learn = !self.no_learn;
        Ok(c)
    }

    fn open_profile(&self) -> Result<Option<Profile>> {
        if self.no_profile {
            return Ok(None);
        }
        let path = self.profile.clone().unwrap_or_else(Profile::default_path);
        Ok(Some(Profile::open(&path).with_context(|| {
            format!("open profile {}", path.display())
        })?))
    }

    fn engine(&self) -> Result<Arc<Engine>> {
        let engine = Engine::new(self.config()?, self.open_profile()?);
        Ok(Arc::new(attach_reranker(engine, self)?))
    }
}

#[cfg(feature = "neural-candle")]
fn attach_reranker(engine: Engine, args: &EngineArgs) -> Result<Engine> {
    match (&args.model, &args.tokenizer) {
        (Some(m), Some(t)) => {
            let r = koto_reranker::CandleReranker::load(m, t).map_err(|e| anyhow!(e))?;
            Ok(engine.with_reranker(Box::new(r)))
        }
        (None, None) if args.neural => {
            let (m, t) = koto_reranker::CandleReranker::default_model_paths().ok_or_else(|| {
                anyhow!(
                    "no default Qwen2 GGUF model found in ~/Library/Application Support/Koto/models/"
                )
            })?;
            let r = koto_reranker::CandleReranker::load(&m, &t).map_err(|e| anyhow!(e))?;
            Ok(engine.with_reranker(Box::new(r)))
        }
        (None, None) => Ok(engine),
        _ => Err(anyhow!("--model and --tokenizer must be given together")),
    }
}

#[cfg(not(feature = "neural-candle"))]
fn attach_reranker(engine: Engine, args: &EngineArgs) -> Result<Engine> {
    if args.neural || args.model.is_some() || args.tokenizer.is_some() {
        return Err(anyhow!(
            "this koto was built without the neural engine; rebuild with `--features neural-candle`"
        ));
    }
    Ok(engine)
}

#[derive(Args)]
struct DecodeArgs {
    /// Key strings to convert (e.g. `bangworeviewzhegepr`).
    #[arg(required = true)]
    inputs: Vec<String>,
    /// Number of candidates to print.
    #[arg(short = 'n', long, default_value_t = 5)]
    top: usize,
    /// Left context (previous word) for bigram / correction context.
    #[arg(long)]
    left: Option<String>,
    /// Print JSON.
    #[arg(long)]
    json: bool,
    /// Print token breakdown and timing.
    #[arg(short, long)]
    verbose: bool,
    #[command(flatten)]
    engine: EngineArgs,
}

fn decode(args: DecodeArgs) -> Result<()> {
    let mut eargs = args.engine.clone();
    eargs.no_learn = true;
    let engine = eargs.engine()?;
    let ctx = DecodeContext {
        left_context: args.left.clone(),
        bundle_id: args.engine.bundle_id.clone(),
    };
    let mut json_out = Vec::new();
    for input in &args.inputs {
        let t = std::time::Instant::now();
        let cands = engine.decode(input, &ctx);
        let elapsed = t.elapsed();
        if args.json {
            json_out.push(serde_json::json!({
                "input": input,
                "micros": elapsed.as_secs_f64() * 1e6,
                "candidates": cands.iter().take(args.top).map(|c| serde_json::json!({
                    "text": c.text,
                    "consumed": c.consumed,
                    "cost": if c.cost.is_finite() { Some(c.cost) } else { None },
                    "tokens": c.tokens.iter().map(|t| serde_json::json!({
                        "surface": t.surface, "key": t.key, "kind": format!("{:?}", t.kind),
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            }));
            continue;
        }
        if args.inputs.len() > 1 || args.verbose {
            println!("{input}");
        }
        for (i, c) in cands.iter().take(args.top).enumerate() {
            if args.verbose {
                let toks: Vec<String> = c
                    .tokens
                    .iter()
                    .map(|t| format!("{}[{}:{:?}]", t.surface, t.key, t.kind))
                    .collect();
                println!(
                    "  {}. {}  ({:.2}) {}",
                    i + 1,
                    c.text,
                    c.cost,
                    toks.join(" ")
                );
            } else {
                println!("  {}. {}", i + 1, c.text);
            }
        }
        if args.verbose {
            println!("  ({:.0} µs)", elapsed.as_secs_f64() * 1e6);
        }
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&json_out)?);
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Decode(a) => decode(a),
        Cmd::Repl(a) => repl::run(a),
        Cmd::Profile(a) => profile_cmd::run(a),
        Cmd::Bench(a) => bench::run(a),
        Cmd::DictBuild(a) => dict::run(a),
    }
}
