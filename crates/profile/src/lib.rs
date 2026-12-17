//! # koto-profile
//!
//! Deterministic personal style evolution — Koto's replacement for on-device fine-tuning.
//! Four transparent layers live in one SQLite database (WAL mode) and are mirrored in memory for
//! sub-microsecond lookups during decoding:
//!
//! 1. **`user_unigrams`** — committed words and phrases with exponentially recency-decayed scores
//!    (`score = Σ exp(-λ·age_days)`), turned into lattice bonuses and user phrase edges.
//! 2. **`user_bigrams`** — personal `(prev, curr)` transitions (`跑一下 → bench`).
//! 3. **`app_word_affinity`** — per host-app (`bundle_id`) word affinity, plus a built-in style
//!    prior that favours English/technical tokens in IDEs & terminals and prose in chat apps.
//! 4. **`user_corrections`** — explicit non-Top-1 picks and implicit backspace-and-retype fixes,
//!    keyed by `(typed key, left context, app)` so the corrected surface becomes `#1` next time.
//!
//! Everything is inspectable and editable through [`Profile::stats`], [`Profile::list`],
//! [`Profile::forget`], [`Profile::export_json`] and [`Profile::import_json`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod app;

use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use koto_decoder::{DecodeContext, Personalizer};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

pub use app::{AppStyle, classify_bundle};

/// Errors from the profile store.
pub type Result<T> = std::result::Result<T, ProfileError>;

/// Profile error.
#[derive(Debug)]
pub enum ProfileError {
    /// SQLite failure.
    Sqlite(rusqlite::Error),
    /// JSON (export/import) failure.
    Json(serde_json::Error),
    /// Filesystem failure.
    Io(std::io::Error),
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sqlite(e) => write!(f, "sqlite: {e}"),
            Self::Json(e) => write!(f, "json: {e}"),
            Self::Io(e) => write!(f, "io: {e}"),
        }
    }
}

impl std::error::Error for ProfileError {}

impl From<rusqlite::Error> for ProfileError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Sqlite(e)
    }
}

impl From<serde_json::Error> for ProfileError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<std::io::Error> for ProfileError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Tunable strengths of the four layers (nats).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileWeights {
    /// Recency half-life in days.
    pub half_life_days: f64,
    /// Unigram bonus scale: `α · ln(1 + score)`.
    pub unigram: f32,
    /// Bigram bonus scale.
    pub bigram: f32,
    /// Learned app-affinity bonus scale.
    pub app: f32,
    /// Built-in English bias in code apps.
    pub code_english_bias: f32,
    /// Built-in English bias in chat apps (usually negative).
    pub chat_english_bias: f32,
    /// Bonus for a correction whose context matches.
    pub correction: f32,
    /// Bonus for a correction in a different left context.
    pub correction_other_ctx: f32,
    /// Multiplier when the correction was made in a different app.
    pub correction_other_app: f32,
    /// Penalty for a surface the user explicitly rejected for this key.
    pub rejected: f32,
}

impl Default for ProfileWeights {
    fn default() -> Self {
        Self {
            half_life_days: 30.0,
            unigram: 1.0,
            bigram: 1.5,
            app: 1.5,
            code_english_bias: 1.5,
            chat_english_bias: -0.5,
            correction: 12.0,
            correction_other_ctx: 10.0,
            correction_other_app: 0.15,
            rejected: 3.0,
        }
    }
}

/// A recency-decayed counter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    /// Raw number of observations.
    pub count: u64,
    /// Decayed score at `last_used`.
    pub score: f64,
    /// Unix seconds of the last observation.
    pub last_used: i64,
}

impl Stat {
    fn decayed(&self, now: i64, lambda: f64) -> f64 {
        let age_days = ((now - self.last_used).max(0) as f64) / 86_400.0;
        self.score * (-lambda * age_days).exp()
    }

    fn bump(&mut self, now: i64, lambda: f64) {
        self.score = self.decayed(now, lambda) + 1.0;
        self.count += 1;
        self.last_used = now;
    }

    fn fresh(now: i64) -> Self {
        Self {
            count: 1,
            score: 1.0,
            last_used: now,
        }
    }
}

/// A remembered correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Correction {
    /// Typed keys.
    pub key: String,
    /// Left context (previous token) at correction time, or empty.
    pub left_ctx: String,
    /// Host app bundle id, or empty.
    pub bundle_id: String,
    /// The surface the user wanted.
    pub surface: String,
    /// The surface the user rejected (the former Top-1), or empty.
    pub rejected: String,
    /// Times observed.
    pub count: u64,
    /// Unix seconds of the last observation.
    pub last_used: i64,
}

/// Which table a listed row comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Table {
    /// `user_unigrams`
    Unigrams,
    /// `user_bigrams`
    Bigrams,
    /// `app_word_affinity`
    AppAffinity,
    /// `user_corrections`
    Corrections,
}

impl Table {
    /// Parses a table name (`unigrams`, `bigrams`, `app`, `corrections`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "unigrams" | "unigram" | "words" => Some(Self::Unigrams),
            "bigrams" | "bigram" => Some(Self::Bigrams),
            "app" | "apps" | "affinity" | "app_affinity" => Some(Self::AppAffinity),
            "corrections" | "correction" => Some(Self::Corrections),
            _ => None,
        }
    }

    /// SQL table name.
    pub fn sql_name(self) -> &'static str {
        match self {
            Self::Unigrams => "user_unigrams",
            Self::Bigrams => "user_bigrams",
            Self::AppAffinity => "app_word_affinity",
            Self::Corrections => "user_corrections",
        }
    }
}

/// One row of [`Profile::list`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ListRow {
    /// Source table.
    pub table: Table,
    /// Human-readable description (`实施 ← shishi`, `跑一下 → bench`, …).
    pub entry: String,
    /// Raw count.
    pub count: u64,
    /// Current decayed score.
    pub score: f64,
    /// Unix seconds of last use.
    pub last_used: i64,
}

/// Summary returned by [`Profile::stats`].
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ProfileStats {
    /// Database path (or `:memory:`).
    pub path: String,
    /// Rows in `user_unigrams`.
    pub unigrams: usize,
    /// Rows in `user_bigrams`.
    pub bigrams: usize,
    /// Rows in `app_word_affinity`.
    pub app_affinity: usize,
    /// Distinct apps with learned affinity.
    pub apps: usize,
    /// Rows in `user_corrections`.
    pub corrections: usize,
    /// Total commits learned.
    pub commits: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UnigramRow {
    surface: String,
    key: String,
    #[serde(flatten)]
    stat: Stat,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BigramRow {
    prev: String,
    curr: String,
    #[serde(flatten)]
    stat: Stat,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AppRow {
    bundle_id: String,
    surface: String,
    #[serde(flatten)]
    stat: Stat,
}

/// Portable JSON export of a profile.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileExport {
    /// Format version.
    pub version: u32,
    unigrams: Vec<UnigramRow>,
    bigrams: Vec<BigramRow>,
    app_affinity: Vec<AppRow>,
    corrections: Vec<Correction>,
}

/// In-memory mirror of the database used for fast decoding lookups.
#[derive(Debug, Default)]
struct Model {
    /// surface → key → stat
    unigrams: HashMap<String, HashMap<String, Stat>>,
    /// key → surfaces
    by_key: HashMap<String, Vec<String>>,
    /// curr → prev → stat
    bigrams: HashMap<String, HashMap<String, Stat>>,
    /// bundle → surface → stat
    app: HashMap<String, HashMap<String, Stat>>,
    /// key → corrections
    corrections: HashMap<String, Vec<Correction>>,
    max_key_len: usize,
    commits: u64,
}

impl Model {
    fn add_key(&mut self, key: &str, surface: &str) {
        let list = self.by_key.entry(key.to_owned()).or_default();
        if !list.iter().any(|s| s == surface) {
            list.push(surface.to_owned());
        }
        self.max_key_len = self.max_key_len.max(key.len());
    }
}

/// One token of a commit, as learned by the profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearnToken {
    /// Raw typed keys (lowercase) that produced the token; empty if unknown.
    pub key: String,
    /// The committed surface.
    pub surface: String,
}

/// The personal profile store.
#[derive(Debug)]
pub struct Profile {
    conn: Connection,
    path: String,
    model: Model,
    weights: ProfileWeights,
    clock: Option<i64>,
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS user_unigrams (
    surface TEXT NOT NULL, key TEXT NOT NULL,
    count INTEGER NOT NULL, score REAL NOT NULL, last_used INTEGER NOT NULL,
    PRIMARY KEY (surface, key));
CREATE TABLE IF NOT EXISTS user_bigrams (
    prev TEXT NOT NULL, curr TEXT NOT NULL,
    count INTEGER NOT NULL, score REAL NOT NULL, last_used INTEGER NOT NULL,
    PRIMARY KEY (prev, curr));
CREATE TABLE IF NOT EXISTS app_word_affinity (
    bundle_id TEXT NOT NULL, surface TEXT NOT NULL,
    count INTEGER NOT NULL, score REAL NOT NULL, last_used INTEGER NOT NULL,
    PRIMARY KEY (bundle_id, surface));
CREATE TABLE IF NOT EXISTS user_corrections (
    key TEXT NOT NULL, left_ctx TEXT NOT NULL DEFAULT '', bundle_id TEXT NOT NULL DEFAULT '',
    surface TEXT NOT NULL, rejected TEXT NOT NULL DEFAULT '',
    count INTEGER NOT NULL, last_used INTEGER NOT NULL,
    PRIMARY KEY (key, left_ctx, bundle_id, surface));
";

impl Profile {
    /// Opens (or creates) a profile database at `path`, enabling WAL.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path)?;
        Self::init(conn, path.display().to_string())
    }

    /// Opens a throw-away in-memory profile.
    pub fn open_in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?, ":memory:".to_owned())
    }

    /// Default location: `~/Library/Application Support/Koto/profile.db`.
    pub fn default_path() -> std::path::PathBuf {
        let home = std::env::var_os("HOME").unwrap_or_default();
        std::path::PathBuf::from(home).join("Library/Application Support/Koto/profile.db")
    }

    fn init(conn: Connection, path: String) -> Result<Self> {
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.busy_timeout(std::time::Duration::from_millis(500))?;
        conn.execute_batch(SCHEMA)?;
        let mut p = Self {
            conn,
            path,
            model: Model::default(),
            weights: ProfileWeights::default(),
            clock: None,
        };
        p.reload()?;
        Ok(p)
    }

    /// Current layer weights.
    pub fn weights(&self) -> &ProfileWeights {
        &self.weights
    }

    /// Replaces layer weights.
    pub fn set_weights(&mut self, w: ProfileWeights) {
        self.weights = w;
    }

    /// Pins the clock (unix seconds) for deterministic tests; `None` uses the system clock.
    pub fn set_clock(&mut self, now: Option<i64>) {
        self.clock = now;
    }

    fn now(&self) -> i64 {
        self.clock.unwrap_or_else(now_unix)
    }

    fn lambda(&self) -> f64 {
        std::f64::consts::LN_2 / self.weights.half_life_days.max(0.01)
    }

    /// Reloads the in-memory model from SQLite.
    pub fn reload(&mut self) -> Result<()> {
        let mut m = Model::default();
        {
            let mut st = self
                .conn
                .prepare("SELECT surface, key, count, score, last_used FROM user_unigrams")?;
            let rows = st.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    Stat {
                        count: r.get::<_, i64>(2)? as u64,
                        score: r.get(3)?,
                        last_used: r.get(4)?,
                    },
                ))
            })?;
            for row in rows {
                let (surface, key, stat) = row?;
                if !key.is_empty() {
                    m.add_key(&key, &surface);
                }
                m.unigrams.entry(surface).or_default().insert(key, stat);
            }
            let mut st = self
                .conn
                .prepare("SELECT prev, curr, count, score, last_used FROM user_bigrams")?;
            let rows = st.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    Stat {
                        count: r.get::<_, i64>(2)? as u64,
                        score: r.get(3)?,
                        last_used: r.get(4)?,
                    },
                ))
            })?;
            for row in rows {
                let (prev, curr, stat) = row?;
                m.bigrams.entry(curr).or_default().insert(prev, stat);
            }
            let mut st = self.conn.prepare(
                "SELECT bundle_id, surface, count, score, last_used FROM app_word_affinity",
            )?;
            let rows = st.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    Stat {
                        count: r.get::<_, i64>(2)? as u64,
                        score: r.get(3)?,
                        last_used: r.get(4)?,
                    },
                ))
            })?;
            for row in rows {
                let (bundle, surface, stat) = row?;
                m.app.entry(bundle).or_default().insert(surface, stat);
            }
            let mut st = self.conn.prepare(
                "SELECT key, left_ctx, bundle_id, surface, rejected, count, last_used FROM user_corrections",
            )?;
            let rows = st.query_map([], |r| {
                Ok(Correction {
                    key: r.get(0)?,
                    left_ctx: r.get(1)?,
                    bundle_id: r.get(2)?,
                    surface: r.get(3)?,
                    rejected: r.get(4)?,
                    count: r.get::<_, i64>(5)? as u64,
                    last_used: r.get(6)?,
                })
            })?;
            for row in rows {
                let c = row?;
                m.add_key(&c.key, &c.surface);
                m.corrections.entry(c.key.clone()).or_default().push(c);
            }
            m.commits = self
                .conn
                .query_row("SELECT value FROM meta WHERE key = 'commits'", [], |r| {
                    r.get::<_, String>(0)
                })
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
        }
        self.model = m;
        Ok(())
    }

    /// Learns one committed sequence of tokens (layers 1–3).
    pub fn learn_commit(
        &mut self,
        tokens: &[LearnToken],
        left_context: Option<&str>,
        bundle_id: Option<&str>,
    ) -> Result<()> {
        let now = self.now();
        let lambda = self.lambda();
        let tx = self.conn.transaction()?;
        let mut prev: Option<String> = left_context.map(str::to_owned).filter(|s| !s.is_empty());
        for t in tokens {
            let surface = t.surface.trim();
            if surface.is_empty() {
                continue;
            }
            let key = t.key.to_ascii_lowercase();
            // Layer 1: unigram (per surface × key).
            let stat = self
                .model
                .unigrams
                .entry(surface.to_owned())
                .or_default()
                .entry(key.clone())
                .and_modify(|s| s.bump(now, lambda))
                .or_insert_with(|| Stat::fresh(now));
            let stat = *stat;
            tx.execute(
                "INSERT INTO user_unigrams (surface, key, count, score, last_used) VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(surface, key) DO UPDATE SET count = excluded.count, score = excluded.score, last_used = excluded.last_used",
                params![surface, key, stat.count as i64, stat.score, stat.last_used],
            )?;
            if !key.is_empty() {
                self.model.add_key(&key, surface);
            }
            // Layer 2: bigram from the previous token.
            if let Some(p) = prev.as_deref() {
                let stat = *self
                    .model
                    .bigrams
                    .entry(surface.to_owned())
                    .or_default()
                    .entry(p.to_owned())
                    .and_modify(|s| s.bump(now, lambda))
                    .or_insert_with(|| Stat::fresh(now));
                tx.execute(
                    "INSERT INTO user_bigrams (prev, curr, count, score, last_used) VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(prev, curr) DO UPDATE SET count = excluded.count, score = excluded.score, last_used = excluded.last_used",
                    params![p, surface, stat.count as i64, stat.score, stat.last_used],
                )?;
            }
            // Layer 3: per-app affinity.
            if let Some(b) = bundle_id.filter(|b| !b.is_empty()) {
                let stat = *self
                    .model
                    .app
                    .entry(b.to_owned())
                    .or_default()
                    .entry(surface.to_owned())
                    .and_modify(|s| s.bump(now, lambda))
                    .or_insert_with(|| Stat::fresh(now));
                tx.execute(
                    "INSERT INTO app_word_affinity (bundle_id, surface, count, score, last_used) VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(bundle_id, surface) DO UPDATE SET count = excluded.count, score = excluded.score, last_used = excluded.last_used",
                    params![b, surface, stat.count as i64, stat.score, stat.last_used],
                )?;
            }
            prev = Some(surface.to_owned());
        }
        self.model.commits += 1;
        tx.execute(
            "INSERT INTO meta (key, value) VALUES ('commits', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![self.model.commits.to_string()],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Records a correction (layer 4): for `key`, the user wanted `surface` instead of `rejected`.
    pub fn learn_correction(
        &mut self,
        key: &str,
        left_context: Option<&str>,
        bundle_id: Option<&str>,
        surface: &str,
        rejected: &str,
    ) -> Result<()> {
        let key = key.to_ascii_lowercase();
        if key.is_empty() || surface.is_empty() || surface == rejected {
            return Ok(());
        }
        let now = self.now();
        let left = left_context.unwrap_or("").to_owned();
        let bundle = bundle_id.unwrap_or("").to_owned();
        let list = self.model.corrections.entry(key.clone()).or_default();
        let c = if let Some(c) = list
            .iter_mut()
            .find(|c| c.left_ctx == left && c.bundle_id == bundle && c.surface == surface)
        {
            c.count += 1;
            c.last_used = now;
            if !rejected.is_empty() {
                c.rejected = rejected.to_owned();
            }
            c.clone()
        } else {
            let c = Correction {
                key: key.clone(),
                left_ctx: left,
                bundle_id: bundle,
                surface: surface.to_owned(),
                rejected: rejected.to_owned(),
                count: 1,
                last_used: now,
            };
            list.push(c.clone());
            c
        };
        self.model.add_key(&key, surface);
        self.conn.execute(
            "INSERT INTO user_corrections (key, left_ctx, bundle_id, surface, rejected, count, last_used)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(key, left_ctx, bundle_id, surface) DO UPDATE SET rejected = excluded.rejected,
               count = excluded.count, last_used = excluded.last_used",
            params![c.key, c.left_ctx, c.bundle_id, c.surface, c.rejected, c.count as i64, c.last_used],
        )?;
        Ok(())
    }

    /// Row counts and totals.
    pub fn stats(&self) -> Result<ProfileStats> {
        let count = |t: &str| -> Result<usize> {
            Ok(self
                .conn
                .query_row(&format!("SELECT COUNT(*) FROM {t}"), [], |r| {
                    r.get::<_, i64>(0)
                })? as usize)
        };
        Ok(ProfileStats {
            path: self.path.clone(),
            unigrams: count("user_unigrams")?,
            bigrams: count("user_bigrams")?,
            app_affinity: count("app_word_affinity")?,
            apps: self.conn.query_row(
                "SELECT COUNT(DISTINCT bundle_id) FROM app_word_affinity",
                [],
                |r| r.get::<_, i64>(0),
            )? as usize,
            corrections: count("user_corrections")?,
            commits: self.model.commits,
        })
    }

    /// Lists learned entries, highest current score first.
    pub fn list(&self, table: Option<Table>, limit: usize) -> Vec<ListRow> {
        let now = self.now();
        let lambda = self.lambda();
        let mut rows = Vec::new();
        let want = |t: Table| table.is_none_or(|x| x == t);
        if want(Table::Unigrams) {
            for (surface, keys) in &self.model.unigrams {
                for (key, s) in keys {
                    rows.push(ListRow {
                        table: Table::Unigrams,
                        entry: if key.is_empty() {
                            surface.clone()
                        } else {
                            format!("{surface} ← {key}")
                        },
                        count: s.count,
                        score: s.decayed(now, lambda),
                        last_used: s.last_used,
                    });
                }
            }
        }
        if want(Table::Bigrams) {
            for (curr, prevs) in &self.model.bigrams {
                for (prev, s) in prevs {
                    rows.push(ListRow {
                        table: Table::Bigrams,
                        entry: format!("{prev} → {curr}"),
                        count: s.count,
                        score: s.decayed(now, lambda),
                        last_used: s.last_used,
                    });
                }
            }
        }
        if want(Table::AppAffinity) {
            for (bundle, words) in &self.model.app {
                for (w, s) in words {
                    rows.push(ListRow {
                        table: Table::AppAffinity,
                        entry: format!("{bundle}: {w}"),
                        count: s.count,
                        score: s.decayed(now, lambda),
                        last_used: s.last_used,
                    });
                }
            }
        }
        if want(Table::Corrections) {
            for list in self.model.corrections.values() {
                for c in list {
                    let mut entry = format!("{} → {}", c.key, c.surface);
                    if !c.rejected.is_empty() {
                        entry.push_str(&format!(" (not {})", c.rejected));
                    }
                    if !c.left_ctx.is_empty() {
                        entry.push_str(&format!(" after {}", c.left_ctx));
                    }
                    if !c.bundle_id.is_empty() {
                        entry.push_str(&format!(" in {}", c.bundle_id));
                    }
                    rows.push(ListRow {
                        table: Table::Corrections,
                        entry,
                        count: c.count,
                        score: c.count as f64,
                        last_used: c.last_used,
                    });
                }
            }
        }
        rows.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(b.last_used.cmp(&a.last_used))
                .then(a.entry.cmp(&b.entry))
        });
        rows.truncate(limit);
        rows
    }

    /// Deletes every learned row mentioning `word` (as surface, key, context or rejection).
    /// Returns the number of rows removed.
    pub fn forget(&mut self, word: &str) -> Result<usize> {
        let tx = self.conn.transaction()?;
        let mut n = 0;
        n += tx.execute(
            "DELETE FROM user_unigrams WHERE surface = ?1 OR key = ?1",
            params![word],
        )?;
        n += tx.execute(
            "DELETE FROM user_bigrams WHERE prev = ?1 OR curr = ?1",
            params![word],
        )?;
        n += tx.execute(
            "DELETE FROM app_word_affinity WHERE surface = ?1 OR bundle_id = ?1",
            params![word],
        )?;
        n += tx.execute(
            "DELETE FROM user_corrections WHERE surface = ?1 OR key = ?1 OR rejected = ?1 OR left_ctx = ?1",
            params![word],
        )?;
        tx.commit()?;
        self.reload()?;
        Ok(n)
    }

    /// Removes everything.
    pub fn clear(&mut self) -> Result<()> {
        self.conn.execute_batch(
            "DELETE FROM user_unigrams; DELETE FROM user_bigrams; DELETE FROM app_word_affinity;
             DELETE FROM user_corrections; DELETE FROM meta;",
        )?;
        self.reload()
    }

    /// Exports every layer as pretty JSON.
    pub fn export_json(&self) -> Result<String> {
        let mut ex = ProfileExport {
            version: 1,
            ..Default::default()
        };
        for (surface, keys) in &self.model.unigrams {
            for (key, stat) in keys {
                ex.unigrams.push(UnigramRow {
                    surface: surface.clone(),
                    key: key.clone(),
                    stat: *stat,
                });
            }
        }
        for (curr, prevs) in &self.model.bigrams {
            for (prev, stat) in prevs {
                ex.bigrams.push(BigramRow {
                    prev: prev.clone(),
                    curr: curr.clone(),
                    stat: *stat,
                });
            }
        }
        for (bundle, words) in &self.model.app {
            for (surface, stat) in words {
                ex.app_affinity.push(AppRow {
                    bundle_id: bundle.clone(),
                    surface: surface.clone(),
                    stat: *stat,
                });
            }
        }
        for list in self.model.corrections.values() {
            ex.corrections.extend(list.iter().cloned());
        }
        ex.unigrams
            .sort_by(|a, b| (&a.surface, &a.key).cmp(&(&b.surface, &b.key)));
        ex.bigrams
            .sort_by(|a, b| (&a.prev, &a.curr).cmp(&(&b.prev, &b.curr)));
        ex.app_affinity
            .sort_by(|a, b| (&a.bundle_id, &a.surface).cmp(&(&b.bundle_id, &b.surface)));
        ex.corrections
            .sort_by(|a, b| (&a.key, &a.surface).cmp(&(&b.key, &b.surface)));
        Ok(serde_json::to_string_pretty(&ex)?)
    }

    /// Merges a JSON export into this profile (rows replace existing rows with the same key).
    /// Returns the number of rows imported.
    pub fn import_json(&mut self, json: &str) -> Result<usize> {
        let ex: ProfileExport = serde_json::from_str(json)?;
        let tx = self.conn.transaction()?;
        let mut n = 0;
        for r in &ex.unigrams {
            n += tx.execute(
                "INSERT OR REPLACE INTO user_unigrams (surface, key, count, score, last_used) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![r.surface, r.key, r.stat.count as i64, r.stat.score, r.stat.last_used],
            )?;
        }
        for r in &ex.bigrams {
            n += tx.execute(
                "INSERT OR REPLACE INTO user_bigrams (prev, curr, count, score, last_used) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![r.prev, r.curr, r.stat.count as i64, r.stat.score, r.stat.last_used],
            )?;
        }
        for r in &ex.app_affinity {
            n += tx.execute(
                "INSERT OR REPLACE INTO app_word_affinity (bundle_id, surface, count, score, last_used) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![r.bundle_id, r.surface, r.stat.count as i64, r.stat.score, r.stat.last_used],
            )?;
        }
        for c in &ex.corrections {
            n += tx.execute(
                "INSERT OR REPLACE INTO user_corrections (key, left_ctx, bundle_id, surface, rejected, count, last_used)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![c.key, c.left_ctx, c.bundle_id, c.surface, c.rejected, c.count as i64, c.last_used],
            )?;
        }
        tx.commit()?;
        self.reload()?;
        Ok(n)
    }

    fn correction_bonus(&self, key: &str, surface: &str, ctx: &DecodeContext) -> f32 {
        let Some(list) = self.model.corrections.get(key) else {
            return 0.0;
        };
        let w = &self.weights;
        let left = ctx.left_context.as_deref().unwrap_or("");
        let bundle = ctx.bundle_id.as_deref().unwrap_or("");
        let mut best: f32 = 0.0;
        let mut rejected = false;
        for c in list {
            if c.surface == surface {
                let base = if c.left_ctx.is_empty() || c.left_ctx == left {
                    w.correction
                } else {
                    w.correction_other_ctx
                };
                let app = if c.bundle_id.is_empty() || c.bundle_id == bundle {
                    1.0
                } else {
                    w.correction_other_app
                };
                best = best.max((base + (1.0 + c.count as f32).ln()) * app);
            } else if c.rejected == surface && (c.bundle_id.is_empty() || c.bundle_id == bundle) {
                rejected = true;
            }
        }
        if best > 0.0 {
            best
        } else if rejected {
            -w.rejected
        } else {
            0.0
        }
    }
}

impl Personalizer for Profile {
    fn phrases_for_key(&self, key: &str, _ctx: &DecodeContext, out: &mut Vec<String>) {
        if let Some(list) = self.model.by_key.get(key) {
            out.extend(list.iter().cloned());
        }
    }

    fn max_phrase_key_len(&self) -> usize {
        self.model.max_key_len
    }

    fn token_bonus(&self, key: &str, surface: &str, _english: bool, ctx: &DecodeContext) -> f32 {
        let now = self.now();
        let lambda = self.lambda();
        let w = &self.weights;
        let mut bonus = 0.0f32;
        if let Some(keys) = self.model.unigrams.get(surface) {
            let s: f64 = keys.values().map(|s| s.decayed(now, lambda)).sum();
            bonus += w.unigram * (1.0 + s as f32).ln();
        }
        if let Some(bundle) = ctx.bundle_id.as_deref()
            && let Some(s) = self.model.app.get(bundle).and_then(|m| m.get(surface))
        {
            bonus += w.app * (1.0 + s.decayed(now, lambda) as f32).ln();
        }
        bonus + self.correction_bonus(key, surface, ctx)
    }

    fn has_bigram_to(&self, surface: &str) -> bool {
        self.model.bigrams.contains_key(surface)
    }

    fn bigram_bonus(&self, prev: &str, curr: &str) -> f32 {
        self.model
            .bigrams
            .get(curr)
            .and_then(|m| m.get(prev))
            .map(|s| self.weights.bigram * (1.0 + s.decayed(self.now(), self.lambda()) as f32).ln())
            .unwrap_or(0.0)
    }

    fn english_bias(&self, ctx: &DecodeContext) -> f32 {
        match ctx.bundle_id.as_deref().map(classify_bundle) {
            Some(AppStyle::Code) => self.weights.code_english_bias,
            Some(AppStyle::Chat) => self.weights.chat_english_bias,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests;
