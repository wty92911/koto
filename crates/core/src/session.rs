//! The per-client IME session state machine.

use std::sync::Arc;

use koto_decoder::text::is_cjk;
use koto_decoder::{Candidate, DecodeContext, TokenKind, join_tokens};
use koto_phonetics::{Scheme, ShuangpinScheme};
use koto_profile::LearnToken;

use crate::engine::Engine;
use crate::punct::{PunctState, map_punct};

/// Input mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Pinyin / mixed decoding (`中`).
    Chinese,
    /// Direct English pass-through (`En`).
    English,
}

impl Mode {
    /// Indicator label (`中` / `En`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Chinese => "中",
            Self::English => "En",
        }
    }
}

/// A key event delivered by the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    /// A printable character (already shifted, e.g. `A`, `?`).
    Char(char),
    /// Space bar.
    Space,
    /// Return / Enter.
    Enter,
    /// Backspace.
    Backspace,
    /// Escape.
    Escape,
    /// Tab.
    Tab,
    /// Left arrow.
    Left,
    /// Right arrow.
    Right,
    /// Up arrow.
    Up,
    /// Down arrow.
    Down,
    /// Page up.
    PageUp,
    /// Page down.
    PageDown,
    /// A lone tap of Left or Right Shift (pressed and released with no other key).
    ShiftTap,
}

#[derive(Debug, Clone)]
struct Segment {
    key: String,
    surface: String,
    tokens: Vec<LearnToken>,
}

#[derive(Debug, Clone)]
struct Pick {
    key: String,
    surface: String,
    rejected: String,
    left_ctx: Option<String>,
}

#[derive(Debug, Clone)]
struct LastCommit {
    key: String,
    text: String,
    left_ctx: Option<String>,
}

/// Snapshot of what the host should display.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct View {
    /// Marked (pre-edit) text.
    pub preedit: String,
    /// Candidates on the current page.
    pub candidates: Vec<String>,
    /// Index of the highlighted candidate within the page.
    pub highlighted: usize,
    /// Zero-based page number.
    pub page: usize,
    /// Whether a previous page exists.
    pub has_prev: bool,
    /// Whether a next page exists.
    pub has_next: bool,
}

/// One IME session (one per host text client).
#[derive(Debug)]
pub struct Session {
    engine: Arc<Engine>,
    mode: Mode,
    input: String,
    literal: bool,
    fixed: Vec<Segment>,
    fixed_len: usize,
    picks: Vec<Pick>,
    candidates: Vec<Candidate>,
    highlighted: usize,
    page: usize,
    commit: String,
    bundle_id: Option<String>,
    left_ctx: Option<String>,
    last_char: Option<char>,
    last_commit: Option<LastCommit>,
    retype: Option<LastCommit>,
    punct: PunctState,
    async_neural: bool,
}

impl Session {
    /// Creates a session on a shared engine.
    pub fn new(engine: Arc<Engine>) -> Self {
        Self {
            engine,
            mode: Mode::Chinese,
            input: String::new(),
            literal: false,
            fixed: Vec::new(),
            fixed_len: 0,
            picks: Vec::new(),
            candidates: Vec::new(),
            highlighted: 0,
            page: 0,
            commit: String::new(),
            bundle_id: None,
            left_ctx: None,
            last_char: None,
            last_commit: None,
            retype: None,
            punct: PunctState::default(),
            async_neural: false,
        }
    }

    /// Enables Frame-0 fast synchronous decoding so the GUI host can run neural decoding
    /// asynchronously on a background thread without blocking keystrokes.
    pub fn set_async_neural(&mut self, enabled: bool) {
        self.async_neural = enabled;
    }

    /// Current unfixed input slice and effective left context for asynchronous neural refinement.
    pub fn neural_target(&self) -> Option<(String, Option<String>)> {
        if self.input.is_empty() || self.literal || self.mode != Mode::Chinese {
            return None;
        }
        let rest = self.rest();
        if rest.len() < 2 {
            return None;
        }
        let left = self
            .fixed
            .last()
            .map(|s| s.surface.clone())
            .or_else(|| self.left_ctx.clone());
        Some((rest.to_owned(), left))
    }

    /// Applies asynchronously computed neural candidates if the session is still on the exact
    /// same unfixed input slice (`expected_rest`). Returns `true` if the candidate list changed.
    pub fn apply_neural_candidates(&mut self, expected_rest: &str, cands: Vec<Candidate>) -> bool {
        if self.literal || self.mode != Mode::Chinese || self.rest() != expected_rest {
            return false;
        }
        if cands.is_empty() {
            return false;
        }
        // Only overwrite if the user hasn't manually paged/moved highlight away from #1.
        if self.page != 0 || self.highlighted != 0 {
            return false;
        }
        self.candidates = cands;
        true
    }

    /// The engine.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Current mode.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Sets the mode, committing any composition as typed.
    pub fn set_mode(&mut self, mode: Mode) {
        if mode != self.mode {
            self.commit_raw();
            self.mode = mode;
        }
    }

    /// Toggles `中` / `En` (what a lone Shift tap does).
    pub fn toggle_mode(&mut self) {
        let next = match self.mode {
            Mode::Chinese => Mode::English,
            Mode::English => Mode::Chinese,
        };
        self.set_mode(next);
    }

    /// Sets the active host app bundle id.
    pub fn set_bundle_id(&mut self, bundle_id: Option<&str>) {
        let new = bundle_id.filter(|b| !b.is_empty()).map(str::to_owned);
        if new != self.bundle_id {
            self.bundle_id = new;
            self.focus_changed();
        }
    }

    /// Active bundle id.
    pub fn bundle_id(&self) -> Option<&str> {
        self.bundle_id.as_deref()
    }

    /// Forgets cross-commit context (call when focus or cursor moves).
    pub fn focus_changed(&mut self) {
        self.left_ctx = None;
        self.last_char = None;
        self.last_commit = None;
        self.retype = None;
    }

    /// True while a composition is active.
    pub fn is_composing(&self) -> bool {
        !self.input.is_empty()
    }

    /// Takes the text to insert into the host (empty if none).
    pub fn take_commit(&mut self) -> String {
        std::mem::take(&mut self.commit)
    }

    /// All candidates for the current remainder.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// Clears the composition without committing.
    pub fn reset(&mut self) {
        self.input.clear();
        self.literal = false;
        self.fixed.clear();
        self.fixed_len = 0;
        self.picks.clear();
        self.candidates.clear();
        self.highlighted = 0;
        self.page = 0;
    }

    fn ctx(&self) -> DecodeContext {
        DecodeContext {
            left_context: self.left_ctx.clone(),
            bundle_id: self.bundle_id.clone(),
        }
    }

    fn page_size(&self) -> usize {
        self.engine.config().page_size.clamp(1, 9)
    }

    fn rest(&self) -> &str {
        &self.input[self.fixed_len..]
    }

    /// What the host should display right now.
    pub fn view(&self) -> View {
        if self.input.is_empty() {
            return View::default();
        }
        let ps = self.page_size();
        let start = self.page * ps;
        let candidates: Vec<String> = self
            .candidates
            .iter()
            .skip(start)
            .take(ps)
            .map(|c| c.text.clone())
            .collect();
        let mut preedit: String = self.fixed.iter().map(|s| s.surface.as_str()).collect();
        preedit.push_str(self.rest());
        View {
            preedit,
            highlighted: self.highlighted.min(candidates.len().saturating_sub(1)),
            candidates,
            page: self.page,
            has_prev: self.page > 0,
            has_next: start + ps < self.candidates.len(),
        }
    }

    fn refresh(&mut self) {
        self.highlighted = 0;
        self.page = 0;
        if self.input.is_empty() {
            self.candidates.clear();
            return;
        }
        if self.literal {
            self.candidates = self.literal_candidates();
            return;
        }
        let rest = self.rest().to_owned();
        if rest.is_empty() {
            self.candidates.clear();
            return;
        }
        let mut ctx = self.ctx();
        if let Some(last) = self.fixed.last() {
            ctx.left_context = Some(last.surface.clone());
        }
        self.candidates = if self.async_neural {
            self.engine.decode_fast(&rest, &ctx)
        } else {
            self.engine.decode(&rest, &ctx)
        };
    }

    fn literal_candidates(&self) -> Vec<Candidate> {
        let lit = Candidate {
            text: self.input.clone(),
            tokens: vec![koto_decoder::Token {
                surface: self.input.clone(),
                key: self.input.to_ascii_lowercase(),
                start: 0,
                end: self.input.len(),
                kind: TokenKind::Raw,
            }],
            consumed: self.input.len(),
            cost: 0.0,
            sentence: true,
        };
        let mut out = vec![lit];
        let en = self.engine.decoder().english();
        let key = self.input.to_ascii_lowercase();
        let exact = en.exact(&key).map(|e| e.surface.clone());
        let completions = en
            .completions(&key, 6)
            .into_iter()
            .map(|e| e.surface.clone());
        for s in exact.chain(completions) {
            if out.iter().any(|c| c.text == s) {
                continue;
            }
            out.push(Candidate {
                text: s.clone(),
                tokens: vec![koto_decoder::Token {
                    surface: s,
                    key: key.clone(),
                    start: 0,
                    end: self.input.len(),
                    kind: TokenKind::English,
                }],
                consumed: self.input.len(),
                cost: 1.0,
                sentence: true,
            });
        }
        out
    }

    /// Handles a key. Returns `true` if the IME consumed it (the host must not insert it).
    pub fn handle_key(&mut self, key: Key) -> bool {
        if key == Key::ShiftTap {
            self.toggle_mode();
            return true;
        }
        if self.mode == Mode::English {
            self.observe_passthrough(key);
            return false;
        }
        if self.input.is_empty() {
            return self.handle_idle(key);
        }
        self.handle_composing(key)
    }

    fn observe_passthrough(&mut self, key: Key) {
        match key {
            Key::Char(c) => {
                self.last_char = Some(c);
                self.left_ctx = None;
                self.last_commit = None;
                self.retype = None;
            }
            Key::Space | Key::Enter | Key::Tab => {
                self.last_char = None;
                self.left_ctx = None;
                self.last_commit = None;
                self.retype = None;
            }
            Key::Backspace => {
                if let Some(lc) = self.last_commit.clone() {
                    self.retype = Some(lc);
                }
                self.last_char = None;
            }
            _ => self.focus_changed(),
        }
    }

    fn is_syllable_key(&self, c: char) -> bool {
        c.is_ascii_lowercase()
            || (c == ';'
                && self.engine.config().decoder.scheme
                    == Scheme::Shuangpin(ShuangpinScheme::Microsoft))
    }

    fn handle_idle(&mut self, key: Key) -> bool {
        match key {
            Key::Char(c) if c.is_ascii_uppercase() => {
                self.literal = true;
                self.input.push(c);
                self.refresh();
                true
            }
            Key::Char(c) if c.is_ascii_lowercase() => {
                self.input.push(c);
                self.refresh();
                true
            }
            Key::Char(c) => {
                let after_digit = self.last_char.is_some_and(|l| l.is_ascii_digit());
                if let Some(p) = map_punct(c, after_digit, &mut self.punct) {
                    self.emit(&p, None);
                    self.left_ctx = None;
                    return true;
                }
                self.observe_passthrough(key);
                false
            }
            _ => {
                self.observe_passthrough(key);
                false
            }
        }
    }

    fn handle_composing(&mut self, key: Key) -> bool {
        let ps = self.page_size();
        match key {
            Key::Char(c) if self.literal => {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | '+' | '#' | '@')
                {
                    self.input.push(c);
                    self.refresh();
                } else {
                    self.select(0);
                    self.handle_idle(Key::Char(c));
                }
                true
            }
            Key::Char(c) if self.is_syllable_key(c) || c.is_ascii_uppercase() => {
                self.input.push(c);
                self.refresh();
                true
            }
            Key::Char('\'') => {
                if !self.input.ends_with('\'') {
                    self.input.push('\'');
                    self.refresh();
                }
                true
            }
            Key::Char(c @ '1'..='9') => {
                let idx = self.page * ps + (c as usize - '1' as usize);
                if idx < self.candidates.len() {
                    self.select(idx);
                }
                true
            }
            Key::Char('0') => true,
            Key::Char('-') | Key::Char('[') | Key::PageUp | Key::Up => {
                self.page = self.page.saturating_sub(1);
                self.highlighted = 0;
                true
            }
            Key::Char('=') | Key::Char(']') | Key::PageDown | Key::Down | Key::Tab => {
                if (self.page + 1) * ps < self.candidates.len() {
                    self.page += 1;
                    self.highlighted = 0;
                }
                true
            }
            Key::Left => {
                if self.highlighted > 0 {
                    self.highlighted -= 1;
                } else if self.page > 0 {
                    self.page -= 1;
                    self.highlighted = ps - 1;
                }
                true
            }
            Key::Right => {
                let on_page = self.candidates.len().saturating_sub(self.page * ps).min(ps);
                if self.highlighted + 1 < on_page {
                    self.highlighted += 1;
                } else if (self.page + 1) * ps < self.candidates.len() {
                    self.page += 1;
                    self.highlighted = 0;
                }
                true
            }
            Key::Char(c) => {
                // Punctuation (or any other symbol) ends the composition with the top candidate.
                while self.is_composing() {
                    if !self.select(0) {
                        self.commit_raw();
                    }
                }
                self.handle_idle(Key::Char(c));
                true
            }
            Key::Space => {
                let idx = self.page * ps + self.highlighted;
                self.select(idx.min(self.candidates.len().saturating_sub(1)));
                true
            }
            Key::Enter => {
                self.commit_raw();
                true
            }
            Key::Escape => {
                self.reset();
                true
            }
            Key::Backspace => {
                if self.input.len() > self.fixed_len {
                    self.input.pop();
                } else if let Some(seg) = self.fixed.pop() {
                    // Undo the last partial selection.
                    self.fixed_len -= seg.key.len();
                    self.picks.pop();
                }
                if self.input.is_empty() {
                    self.reset();
                } else {
                    self.refresh();
                }
                true
            }
            Key::ShiftTap => unreachable!("handled earlier"),
        }
    }

    /// Selects candidate `idx` of the full list. Partial candidates fix a prefix and continue.
    pub fn select(&mut self, idx: usize) -> bool {
        let Some(cand) = self.candidates.get(idx).cloned() else {
            return false;
        };
        if cand.consumed == 0 || self.fixed_len + cand.consumed > self.input.len() {
            return false;
        }
        let rest = self.rest().to_owned();
        let left_ctx = self
            .fixed
            .last()
            .map(|s| s.surface.clone())
            .or_else(|| self.left_ctx.clone());
        // Remember non-Top-1 choices as corrections.
        if idx > 0 && !self.literal {
            let key = rest[..cand.consumed].to_ascii_lowercase();
            let top = &self.candidates[0];
            let rejected = if top.consumed == cand.consumed {
                top.text.clone()
            } else {
                top.tokens
                    .iter()
                    .find(|t| t.start == 0 && t.end == cand.consumed)
                    .map(|t| t.surface.clone())
                    .unwrap_or_default()
            };
            self.picks.push(Pick {
                key,
                surface: cand.text.clone(),
                rejected,
                left_ctx: left_ctx.clone(),
            });
        }
        let tokens: Vec<LearnToken> = if cand.tokens.len() == 1
            && cand.tokens[0].kind == TokenKind::Raw
            || idx > 0 && cand.tokens.len() > 1
        {
            // A literal or a deliberately chosen multi-token phrase is learned as one unit.
            vec![LearnToken {
                key: rest[..cand.consumed].to_ascii_lowercase(),
                surface: cand.text.clone(),
            }]
        } else {
            cand.tokens
                .iter()
                .map(|t| LearnToken {
                    key: t.key.to_ascii_lowercase(),
                    surface: t.surface.clone(),
                })
                .collect()
        };
        self.fixed.push(Segment {
            key: rest[..cand.consumed].to_owned(),
            surface: cand.text.clone(),
            tokens,
        });
        self.fixed_len += cand.consumed;
        if self.fixed_len < self.input.len() {
            self.refresh();
            return true;
        }
        self.finish();
        true
    }

    fn finish(&mut self) {
        let pangu = self.engine.config().decoder.pangu;
        let text = join_tokens(self.fixed.iter().map(|s| s.surface.as_str()), pangu);
        let key = self.input.to_ascii_lowercase();
        let ctx = self.ctx();
        let tokens: Vec<LearnToken> = self.fixed.iter().flat_map(|s| s.tokens.clone()).collect();
        self.engine.learn_commit(&tokens, &ctx);
        for p in std::mem::take(&mut self.picks) {
            let pctx = DecodeContext {
                left_context: p.left_ctx,
                bundle_id: self.bundle_id.clone(),
            };
            self.engine
                .learn_correction(&p.key, &pctx, &p.surface, &p.rejected);
        }
        // Implicit correction: the previous commit was backspaced and the same keys re-typed.
        if let Some(prev) = self.retype.take()
            && prev.key == key
            && prev.text != text
        {
            let pctx = DecodeContext {
                left_context: prev.left_ctx.clone(),
                bundle_id: self.bundle_id.clone(),
            };
            self.engine.learn_correction(&key, &pctx, &text, &prev.text);
        }
        let before = self.left_ctx.clone();
        let last_token = tokens.last().map(|t| t.surface.clone());
        self.emit(&text, last_token);
        self.last_commit = Some(LastCommit {
            key,
            text,
            left_ctx: before,
        });
        self.reset();
    }

    fn emit(&mut self, text: &str, last_token: Option<String>) {
        if text.is_empty() {
            return;
        }
        let pangu = self.engine.config().decoder.pangu && self.engine.config().pangu_across_commits;
        if let (Some(a), Some(b)) = (self.last_char, text.chars().next())
            && pangu
            && ((is_cjk(a) && b.is_ascii_alphanumeric())
                || (a.is_ascii_alphanumeric() && is_cjk(b)))
        {
            self.commit.push(' ');
        }
        self.commit.push_str(text);
        self.last_char = text.chars().last();
        self.left_ctx = last_token;
    }

    /// Commits the raw keys as typed (Enter, or Shift toggle mid-composition).
    pub fn commit_raw(&mut self) {
        if self.input.is_empty() {
            return;
        }
        let mut text: String = self.fixed.iter().map(|s| s.surface.as_str()).collect();
        text.push_str(&self.input[self.fixed_len..]);
        self.picks.clear();
        self.emit(&text, None);
        self.last_commit = None;
        self.retype = None;
        self.reset();
    }
}
