//! `koto bench`: accuracy, latency and personalization benchmark.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use clap::Args;
use koto_core::{Engine, EngineConfig, Key, Profile, Session};
use koto_decoder::{
    Candidate, DecodeContext, Decoder, DecoderConfig, NoPersonalizer, Personalizer,
};
use koto_phonetics::{FuzzyConfig, Scheme};
use koto_reranker::{NeuralReranker, NoopReranker, apply_reranker};
use serde::Serialize;

const DEFAULT_SUITE: &str = include_str!("../../../benchmarks/mixed_suite.tsv");
const DEFAULT_PERSONAL: &str = include_str!("../../../benchmarks/personalization.tsv");

/// Arguments for `koto bench`.
#[derive(Args)]
pub struct BenchArgs {
    /// General suite TSV (default: embedded `benchmarks/mixed_suite.tsv`).
    #[arg(long)]
    suite: Option<PathBuf>,
    /// Personalization TSV (default: embedded `benchmarks/personalization.tsv`).
    #[arg(long)]
    personal: Option<PathBuf>,
    /// Timed repetitions per case (after one warm-up).
    #[arg(long, default_value_t = 20)]
    repeat: usize,
    /// Write a JSON report here.
    #[arg(long)]
    json: Option<PathBuf>,
    /// Print every miss.
    #[arg(short, long)]
    verbose: bool,
    /// GGUF model for the neural reranker row (requires `--features neural-candle`).
    #[arg(long)]
    model: Option<PathBuf>,
    /// tokenizer.json for the neural reranker row.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct Case {
    category: String,
    scheme: String,
    options: String,
    input: String,
    expected: String,
}

fn parse_suite(text: &str) -> Result<Vec<Case>> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let c: Vec<&str> = line.split('\t').collect();
        if c.len() < 5 {
            return Err(anyhow!("suite line {}: expected 5 columns", n + 1));
        }
        out.push(Case {
            category: c[0].into(),
            scheme: c[1].into(),
            options: c[2].into(),
            input: c[3].into(),
            expected: c[4].into(),
        });
    }
    Ok(out)
}

fn decoder_config(case: &Case) -> Result<DecoderConfig> {
    let mut cfg = DecoderConfig {
        scheme: Scheme::parse(&case.scheme).ok_or_else(|| anyhow!("bad scheme {}", case.scheme))?,
        ..DecoderConfig::default()
    };
    for opt in case.options.split(',') {
        match opt.trim() {
            "fuzzy" => cfg.fuzzy = FuzzyConfig::all(),
            "typo" => cfg.typo = true,
            "-" | "" => {}
            other => return Err(anyhow!("bad option {other}")),
        }
    }
    Ok(cfg)
}

#[derive(Debug, Default, Clone, Serialize)]
struct Row {
    name: String,
    cases: usize,
    acc1: usize,
    hit3: usize,
    p50_us: f64,
    p95_us: f64,
    max_us: f64,
    mean_us: f64,
    by_category: BTreeMap<String, (usize, usize)>,
    #[serde(skip)]
    top1: Vec<String>,
    misses: Vec<(String, String, String)>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn evaluate(
    name: &str,
    cases: &[Case],
    personal: &dyn Personalizer,
    reranker: Option<&dyn NeuralReranker>,
    repeat: usize,
) -> Result<Row> {
    let mut row = Row {
        name: name.into(),
        cases: cases.len(),
        ..Default::default()
    };
    let mut decoders: BTreeMap<String, Decoder> = BTreeMap::new();
    let mut samples = Vec::with_capacity(cases.len() * repeat);
    let ctx = DecodeContext::default();
    for case in cases {
        let key = format!("{}|{}", case.scheme, case.options);
        if !decoders.contains_key(&key) {
            decoders.insert(key.clone(), Decoder::new(decoder_config(case)?));
        }
        let dec = &decoders[&key];
        let run = || -> Vec<Candidate> {
            let mut c = dec.decode(&case.input, &ctx, personal);
            if let Some(r) = reranker {
                apply_reranker(r, "", &mut c, 3, 1.0);
            }
            c
        };
        let cands = run();
        for _ in 0..repeat {
            let t = Instant::now();
            let c = run();
            samples.push(t.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(c);
        }
        let top: Vec<&str> = cands.iter().take(3).map(|c| c.text.as_str()).collect();
        let ok1 = top.first() == Some(&case.expected.as_str());
        let ok3 = top.contains(&case.expected.as_str());
        row.acc1 += usize::from(ok1);
        row.hit3 += usize::from(ok3);
        let e = row.by_category.entry(case.category.clone()).or_default();
        e.0 += usize::from(ok1);
        e.1 += 1;
        row.top1
            .push(top.first().map(|s| s.to_string()).unwrap_or_default());
        if !ok1 {
            row.misses.push((
                case.input.clone(),
                case.expected.clone(),
                top.first().map(|s| s.to_string()).unwrap_or_default(),
            ));
        }
    }
    samples.sort_by(f64::total_cmp);
    row.p50_us = percentile(&samples, 0.50);
    row.p95_us = percentile(&samples, 0.95);
    row.max_us = samples.last().copied().unwrap_or(0.0);
    row.mean_us = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    Ok(row)
}

#[derive(Debug, Clone)]
enum Step {
    Teach {
        bundle: String,
        context: Option<String>,
        input: String,
        target: String,
        times: usize,
        retype: bool,
    },
    Probe {
        bundle: String,
        left: Option<String>,
        input: String,
        expected: String,
    },
}

fn parse_personal(text: &str) -> Result<Vec<Step>> {
    let dash = |s: &str| (s != "-").then(|| s.to_owned());
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let c: Vec<&str> = line.split('\t').collect();
        let bad = || anyhow!("personalization line {}: malformed", n + 1);
        match c.first().copied() {
            Some(kind @ ("teach" | "retype")) if c.len() >= 6 => out.push(Step::Teach {
                bundle: c[1].into(),
                context: dash(c[2]),
                input: c[3].into(),
                target: c[4].into(),
                times: c[5].trim().parse().map_err(|_| bad())?,
                retype: kind == "retype",
            }),
            Some("probe") if c.len() >= 5 => out.push(Step::Probe {
                bundle: c[1].into(),
                left: dash(c[2]),
                input: c[3].into(),
                expected: c[4].into(),
            }),
            _ => return Err(bad()),
        }
    }
    Ok(out)
}

/// Pads to a terminal display width (CJK counts as two columns).
fn pad(s: &str, width: usize) -> String {
    let w: usize = s
        .chars()
        .map(|c| if (c as u32) >= 0x2E80 { 2 } else { 1 })
        .sum();
    format!("{s}{}", " ".repeat(width.saturating_sub(w)))
}

fn type_keys(s: &mut Session, keys: &str) {
    for c in keys.chars() {
        s.handle_key(Key::Char(c));
    }
}

/// Teaches through the real session state machine. Returns per-step notes.
fn teach(engine: &Arc<Engine>, steps: &[Step]) -> Result<Vec<String>> {
    let mut notes = Vec::new();
    let mut session = Session::new(engine.clone());
    for step in steps {
        let Step::Teach {
            bundle,
            context,
            input,
            target,
            times,
            retype,
        } = step
        else {
            continue;
        };
        for _ in 0..*times {
            session.set_bundle_id(Some(bundle));
            session.focus_changed();
            if let Some(ctx) = context {
                type_keys(&mut session, ctx);
                session.handle_key(Key::Space);
                session.take_commit();
            }
            if *retype {
                type_keys(&mut session, input);
                session.handle_key(Key::Space);
                let first = session.take_commit();
                for _ in first.chars() {
                    session.handle_key(Key::Backspace);
                }
            }
            type_keys(&mut session, input);
            let idx = session
                .candidates()
                .iter()
                .position(|c| c.text == *target && c.consumed == input.len())
                .ok_or_else(|| anyhow!("teach: `{target}` is not among candidates of `{input}`"))?;
            session.select(idx);
            let committed = session.take_commit();
            notes.push(format!(
                "{} {input} → picked #{} {committed} in {bundle}",
                if *retype { "retype" } else { "teach " },
                idx + 1
            ));
        }
    }
    Ok(notes)
}

#[derive(Debug, Serialize)]
struct ProbeResult {
    bundle: String,
    left: Option<String>,
    input: String,
    expected: String,
    before: String,
    after: String,
}

/// Runs the benchmark.
pub fn run(a: BenchArgs) -> Result<()> {
    let suite_text = match &a.suite {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?,
        None => DEFAULT_SUITE.to_owned(),
    };
    let personal_text = match &a.personal {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?,
        None => DEFAULT_PERSONAL.to_owned(),
    };
    let cases = parse_suite(&suite_text)?;
    let steps = parse_personal(&personal_text)?;
    let repeat = a.repeat.max(1);

    // 1. Base lattice.
    let base = evaluate("Lattice", &cases, &NoPersonalizer, None, repeat)?;

    // 2. Personalization: teach through real sessions on a fresh in-memory profile.
    let engine = Arc::new(Engine::new(
        EngineConfig::default(),
        Some(Profile::open_in_memory()?),
    ));
    let notes = teach(&engine, &steps)?;
    let trained_json = engine
        .profile()
        .ok_or_else(|| anyhow!("no profile"))?
        .export_json()?;
    let mut trained = Profile::open_in_memory()?;
    trained.import_json(&trained_json)?;
    let stats = trained.stats()?;

    let plain = Decoder::default();
    let mut probes = Vec::new();
    for step in &steps {
        if let Step::Probe {
            bundle,
            left,
            input,
            expected,
        } = step
        {
            let ctx = DecodeContext {
                left_context: left.clone(),
                bundle_id: Some(bundle.clone()),
            };
            let top = |p: &dyn Personalizer| {
                plain
                    .decode(input, &ctx, p)
                    .first()
                    .map(|c| c.text.clone())
                    .unwrap_or_default()
            };
            probes.push(ProbeResult {
                bundle: bundle.clone(),
                left: left.clone(),
                input: input.clone(),
                expected: expected.clone(),
                before: top(&NoPersonalizer),
                after: top(&trained),
            });
        }
    }

    // 3. General suite with the trained profile (regression check).
    let with_profile = evaluate("Lattice + Profile", &cases, &trained, None, repeat)?;

    // 4. Reranker row.
    let reranker: Box<dyn NeuralReranker> = load_reranker(&a)?;
    let with_reranker = evaluate(
        &format!("Lattice + Reranker ({})", reranker.name()),
        &cases,
        &NoPersonalizer,
        Some(reranker.as_ref()),
        if reranker.name() == "noop" { repeat } else { 1 },
    )?;

    // Report.
    let pct = |n: usize, d: usize| 100.0 * n as f64 / d.max(1) as f64;
    println!(
        "Koto benchmark — {} general cases, {} personalization probes, {} timed runs/case ({} build)",
        cases.len(),
        probes.len(),
        repeat,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    println!(
        "  lexicon: {} zh entries / {} words, {} zh bigrams, {} en/tech terms",
        plain.chinese().len(),
        plain.chinese().word_count(),
        plain.chinese().bigram_count(),
        plain.english().len()
    );
    println!();
    println!(
        "  {:<32} {:>7} {:>7} {:>9} {:>9} {:>9}",
        "configuration", "Acc@1", "Hit@3", "p50", "p95", "max"
    );
    for r in [&base, &with_profile, &with_reranker] {
        println!(
            "  {:<32} {:>6.1}% {:>6.1}% {:>7.0}µs {:>7.0}µs {:>7.0}µs",
            r.name,
            pct(r.acc1, r.cases),
            pct(r.hit3, r.cases),
            r.p50_us,
            r.p95_us,
            r.max_us
        );
    }
    println!();
    println!("  Acc@1 by category (Lattice):");
    for (cat, (ok, n)) in &base.by_category {
        println!("    {cat:<10} {ok:>3}/{n:<3} {:>6.1}%", pct(*ok, *n));
    }
    if a.verbose {
        println!();
        println!("  Lattice misses (input → got, expected):");
        for (input, exp, got) in &base.misses {
            println!("    {input} → {got}   (expected {exp})");
        }
    }

    println!();
    println!(
        "  Personalization — taught through real sessions ({} profile rows: {} unigrams, {} bigrams, {} app, {} corrections):",
        stats.unigrams + stats.bigrams + stats.app_affinity + stats.corrections,
        stats.unigrams,
        stats.bigrams,
        stats.app_affinity,
        stats.corrections
    );
    for n in &notes {
        println!("    · {n}");
    }
    let mut promoted = 0;
    let mut needed = 0;
    let mut isolation_ok = 0;
    let mut isolation = 0;
    println!();
    println!(
        "    {} {} {} {} result",
        pad("probe", 26),
        pad("app", 12),
        pad("before", 24),
        pad("after", 24)
    );
    for p in &probes {
        let ok = p.after == p.expected;
        let kind = if p.before == p.expected {
            isolation += 1;
            isolation_ok += usize::from(ok);
            "kept"
        } else {
            needed += 1;
            promoted += usize::from(ok);
            "→ #1"
        };
        let probe = match &p.left {
            Some(l) => format!("{l} | {}", p.input),
            None => p.input.clone(),
        };
        let app = if p.bundle.starts_with("com.todesktop.") {
            "Cursor"
        } else {
            p.bundle.rsplit('.').next().unwrap_or(&p.bundle)
        };
        println!(
            "    {} {} {} {} {} {}",
            pad(&probe, 26),
            pad(app, 12),
            pad(&p.before, 24),
            pad(&p.after, 24),
            if ok { "✓" } else { "✗" },
            kind
        );
    }
    let regressions: Vec<usize> = (0..cases.len())
        .filter(|&i| base.top1[i] == cases[i].expected && with_profile.top1[i] != cases[i].expected)
        .collect();
    let improved = (0..cases.len())
        .filter(|&i| base.top1[i] != cases[i].expected && with_profile.top1[i] == cases[i].expected)
        .count();
    let changed = (0..cases.len())
        .filter(|&i| base.top1[i] != with_profile.top1[i])
        .count();
    println!();
    println!(
        "  promoted to #1: {promoted}/{needed}   cross-app/context isolation kept: {isolation_ok}/{isolation}"
    );
    println!(
        "  general suite with trained profile: Acc@1 {:.1}% → {:.1}%  (regressions: {}, improved: {}, changed: {})",
        pct(base.acc1, base.cases),
        pct(with_profile.acc1, with_profile.cases),
        regressions.len(),
        improved,
        changed
    );
    for i in &regressions {
        println!(
            "    regression: {} → {} (was {})",
            cases[*i].input, with_profile.top1[*i], base.top1[*i]
        );
    }

    if let Some(path) = &a.json {
        let report = serde_json::json!({
            "suite_cases": cases.len(),
            "repeat": repeat,
            "rows": [base, with_profile, with_reranker],
            "personalization": {
                "probes": probes,
                "promoted": promoted,
                "needed": needed,
                "isolation_kept": isolation_ok,
                "isolation_total": isolation,
                "regressions": regressions.len(),
                "improved": improved,
            },
        });
        std::fs::write(path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("write {}", path.display()))?;
        println!("\n  JSON report written to {}", path.display());
    }
    if promoted < needed || isolation_ok < isolation || !regressions.is_empty() {
        return Err(anyhow!("personalization benchmark failed"));
    }
    Ok(())
}

#[cfg(feature = "neural-candle")]
fn load_reranker(a: &BenchArgs) -> Result<Box<dyn NeuralReranker>> {
    match (&a.model, &a.tokenizer) {
        (Some(m), Some(t)) => Ok(Box::new(
            koto_reranker::CandleReranker::load(m, t).map_err(|e| anyhow!(e))?,
        )),
        _ => Ok(Box::new(NoopReranker)),
    }
}

#[cfg(not(feature = "neural-candle"))]
fn load_reranker(a: &BenchArgs) -> Result<Box<dyn NeuralReranker>> {
    if a.model.is_some() || a.tokenizer.is_some() {
        return Err(anyhow!(
            "rebuild with `--features neural-candle` to bench a neural reranker"
        ));
    }
    Ok(Box::new(NoopReranker))
}
