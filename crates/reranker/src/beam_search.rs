//! Syllable-synchronous Pinyin-constrained neural beam search on stock `candle` Metal.
//!
//! Computes `Y* = argmax_Y [log P_LM(Y | C) + log P_channel(X | Y) + personal_bonus(Y)]`
//! directly inside the quantized Qwen2 language model with batched per-beam KV caches and
//! `logaddexp` marginalization across equivalent BPE tokenizations.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use koto_decoder::{
    Candidate, DecodeContext, DecoderConfig, Personalizer, Token, TokenKind, join_tokens,
};
use koto_phonetics::{GraphOptions, SlotKind, SyllableGraph, build_graph};
use tokenizers::Tokenizer;

use crate::pinyin_index::TokenPinyinIndex;
use crate::qwen2_beam::{BeamKvCache, Qwen2BeamModel};

const BEAM_WIDTH: usize = 8;
const MAX_CHINESE_SYLLABLES: usize = 6;
const MAX_EXPAND_PER_EDGE_GROUP: usize = 24;
const MAX_PHONETIC_PENALTY: f32 = 12.0;

#[inline]
fn logaddexp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[derive(Clone)]
struct SpanCandidate {
    end: usize,
    token_ids: Vec<u32>,
    surface: String,
    kind: TokenKind,
    channel_cost: f32,
}

#[derive(Clone)]
struct BeamHyp {
    score: f32,
    /// KV cache *before* `pending_tokens` have been fed through the model.
    kv: Arc<BeamKvCache>,
    /// Next-token log-probabilities from `kv`.
    log_probs: Arc<Vec<f32>>,
    /// Tokens emitted on the transition arriving at this byte offset (not yet stepped into `kv`).
    pending_tokens: Vec<u32>,
    /// Accumulated display tokens.
    tokens: Vec<Token>,
    /// Normalized surface key for BPE marginalization (`logaddexp`).
    surface_key: String,
}

/// Cached root prefix `(left_context -> (kv, log_probs))` plus cross-keystroke incremental beam
/// buckets so typing additional characters reuses previously computed KV states in O(1).
#[derive(Clone)]
pub struct PrefixCache {
    key: String,
    kv: Arc<BeamKvCache>,
    log_probs: Arc<Vec<f32>>,
    last_input: String,
    last_buckets: Vec<Vec<BeamHyp>>,
}

/// Performs full Pinyin-constrained neural beam search using `Qwen2BeamModel` + `TokenPinyinIndex`.
///
/// If `cancel_gen` changes from `my_gen` mid-decode, aborts cooperatively at the next byte
/// boundary and returns `Err("cancelled")`.
#[allow(clippy::too_many_arguments)]
pub fn decode_constrained_beam(
    model: &Qwen2BeamModel,
    tokenizer: &Tokenizer,
    index: &TokenPinyinIndex,
    prefix_cache: &mut Option<PrefixCache>,
    cancel_gen: Option<(&AtomicU64, u64)>,
    input: &str,
    ctx: &DecodeContext,
    config: &DecoderConfig,
    personal: &dyn Personalizer,
) -> Result<Vec<Candidate>, String> {
    let lower: String = input.chars().map(|c| c.to_ascii_lowercase()).collect();
    if lower.is_empty() || !lower.is_ascii() {
        return Ok(Vec::new());
    }
    let n = lower.len();

    let g_opts = GraphOptions {
        scheme: config.scheme,
        fuzzy: config.fuzzy,
        typo: config.typo,
        penalties: config.penalties,
    };
    let graph = build_graph(&lower, &g_opts);
    let allow_abbrev = !has_clean_exact_coverage(&lower, &graph, index, config.english);

    let spans = build_span_candidates(
        &lower,
        &graph,
        index,
        config,
        ctx,
        personal,
        tokenizer,
        allow_abbrev,
    );

    let left = ctx.left_context.as_deref().unwrap_or("").trim();
    let (root_kv, root_lps) = get_or_prefill_root(model, tokenizer, prefix_cache, left)?;

    let mut buckets: Vec<Vec<BeamHyp>> = vec![Vec::new(); n + 1];
    let mut start_pos = 0usize;

    if let Some(c) = prefix_cache.as_ref()
        && c.key == left
        && !c.last_buckets.is_empty()
        && !c.last_input.is_empty()
        && !allow_abbrev
    {
        let lcp = c
            .last_input
            .as_bytes()
            .iter()
            .zip(lower.as_bytes().iter())
            .take_while(|(a, b)| a == b)
            .count();
        let reuse_up_to = lcp
            .saturating_sub(8)
            .min(c.last_buckets.len().saturating_sub(1));
        if reuse_up_to > 0 {
            buckets[..=reuse_up_to].clone_from_slice(&c.last_buckets[..=reuse_up_to]);
            let bridge_from = reuse_up_to.saturating_sub(12);
            for pos in bridge_from..reuse_up_to {
                for hyp in &c.last_buckets[pos] {
                    expand_hyp_from_pos(
                        hyp,
                        pos,
                        &spans[pos],
                        &lower,
                        ctx,
                        personal,
                        &mut buckets,
                        reuse_up_to,
                    );
                }
            }
            start_pos = reuse_up_to;
        }
    }

    if start_pos == 0 {
        buckets[0].push(BeamHyp {
            score: 0.0,
            kv: root_kv,
            log_probs: root_lps,
            pending_tokens: Vec::new(),
            tokens: Vec::new(),
            surface_key: String::new(),
        });
    }

    let mut stepped_cache: Vec<Vec<BeamHyp>> = if start_pos > 0 {
        prefix_cache
            .as_ref()
            .map(|c| c.last_buckets[..start_pos].to_vec())
            .unwrap_or_else(|| vec![Vec::new(); start_pos])
    } else {
        Vec::with_capacity(n)
    };
    stepped_cache.resize(n, Vec::new());

    for pos in start_pos..n {
        if let Some((gen_atom, expected)) = cancel_gen
            && gen_atom.load(Ordering::Relaxed) != expected
        {
            return Err("cancelled".to_owned());
        }

        let mut hyps = std::mem::take(&mut buckets[pos]);
        if hyps.is_empty() {
            continue;
        }

        hyps = merge_and_prune(hyps, BEAM_WIDTH);
        advance_pending_beams(model, &mut hyps)?;
        stepped_cache[pos] = hyps.clone();

        let pos_spans = &spans[pos];
        if pos_spans.is_empty() {
            continue;
        }

        for hyp in &hyps {
            expand_hyp_from_pos(hyp, pos, pos_spans, &lower, ctx, personal, &mut buckets, 0);
        }
    }

    if let Some(c) = prefix_cache.as_mut()
        && c.key == left
    {
        c.last_input = lower.clone();
        c.last_buckets = stepped_cache;
    }

    // 5. Finalize `buckets[n]`: finish scoring any multi-token tail edges, merge & rank.
    let mut finals = std::mem::take(&mut buckets[n]);
    if finals.is_empty() {
        return Ok(Vec::new());
    }
    finals = merge_and_prune(finals, BEAM_WIDTH * 2);
    // Exact-score only competitive tail hypotheses whose last edge had >1 tokens.
    let top_est = finals.first().map(|h| h.score).unwrap_or(f32::NEG_INFINITY);
    let multi_tail: Vec<usize> = finals
        .iter()
        .enumerate()
        .filter_map(|(i, h)| (h.pending_tokens.len() > 1 && h.score >= top_est - 8.0).then_some(i))
        .collect();
    if !multi_tail.is_empty() {
        let mut sub: Vec<BeamHyp> = multi_tail.iter().map(|&i| finals[i].clone()).collect();
        advance_pending_beams(model, &mut sub)?;
        for (i, h) in multi_tail.into_iter().zip(sub) {
            finals[i] = h;
        }
    }
    finals = merge_and_prune(finals, config.max_sentences.max(8));

    let best_score = finals.first().map(|h| h.score).unwrap_or(0.0);

    let mut out = Vec::with_capacity(finals.len());
    for h in finals {
        let text = join_tokens(h.tokens.iter().map(|t| t.surface.as_str()), config.pangu);
        // Convert log-prob (higher=better) to lattice cost convention (lower=better).
        let cost = (best_score - h.score).max(0.0);
        out.push(Candidate {
            text,
            tokens: h.tokens,
            consumed: n,
            cost,
            sentence: true,
        });
    }
    Ok(out)
}

fn get_or_prefill_root(
    model: &Qwen2BeamModel,
    tokenizer: &Tokenizer,
    cache: &mut Option<PrefixCache>,
    left_context: &str,
) -> Result<(Arc<BeamKvCache>, Arc<Vec<f32>>), String> {
    if let Some(c) = cache.as_ref()
        && c.key == left_context
    {
        return Ok((Arc::clone(&c.kv), Arc::clone(&c.log_probs)));
    }
    // Use Qwen2 ChatML user turn prefix `<|im_start|>user\n` (`151644, 872, 198`) so Instruct
    // checkpoints emit calibrated natural human sentence-start probabilities (instead of raw
    // `<|endoftext|>` document-boundary quirks).
    let mut ids: Vec<u32> = vec![151_644, 872, 198];
    if !left_context.is_empty()
        && let Ok(enc) = tokenizer.encode(left_context, false)
    {
        let ctx_ids = enc.get_ids();
        let keep = ctx_ids.len().min(64);
        ids.extend_from_slice(&ctx_ids[ctx_ids.len() - keep..]);
    }
    let (kv, lps) = model.prefill(&ids).map_err(|e| e.to_string())?;
    *cache = Some(PrefixCache {
        key: left_context.to_owned(),
        kv: Arc::clone(&kv),
        log_probs: Arc::clone(&lps),
        last_input: String::new(),
        last_buckets: Vec::new(),
    });
    Ok((kv, lps))
}

#[allow(clippy::too_many_arguments)]
fn expand_hyp_from_pos(
    hyp: &BeamHyp,
    pos: usize,
    pos_spans: &[SpanCandidate],
    lower: &str,
    ctx: &DecodeContext,
    personal: &dyn Personalizer,
    buckets: &mut [Vec<BeamHyp>],
    min_end_exclusive: usize,
) {
    let prev_surface = hyp.tokens.last().map(|t| t.surface.as_str());
    for sp in pos_spans {
        if sp.end <= min_end_exclusive {
            continue;
        }
        let first_tid = sp.token_ids[0] as usize;
        let first_lp = hyp.log_probs.get(first_tid).copied().unwrap_or(-25.0);
        let est_extra = if sp.token_ids.len() > 1 {
            -1.2 * (sp.token_ids.len() - 1) as f32
        } else {
            0.0
        };
        let mut bonus = 0.0f32;
        if sp.kind != TokenKind::Raw {
            let key_slice = &lower[pos..sp.end];
            let is_en = sp.kind == TokenKind::English;
            bonus += personal.token_bonus(key_slice, &sp.surface, is_en, ctx);
            if is_en {
                bonus += personal.english_bias(ctx);
            }
            if let Some(prev) = prev_surface {
                bonus += personal.bigram_bonus(prev, &sp.surface);
            }
        }
        let new_score = hyp.score + first_lp + est_extra - sp.channel_cost + bonus;
        let mut new_tokens = hyp.tokens.clone();
        new_tokens.push(Token {
            surface: sp.surface.clone(),
            key: lower[pos..sp.end].to_owned(),
            start: pos,
            end: sp.end,
            kind: sp.kind,
        });
        let mut new_key = hyp.surface_key.clone();
        new_key.push_str(&sp.surface.to_ascii_lowercase());
        buckets[sp.end].push(BeamHyp {
            score: new_score,
            kv: Arc::clone(&hyp.kv),
            log_probs: Arc::clone(&hyp.log_probs),
            pending_tokens: sp.token_ids.clone(),
            tokens: new_tokens,
            surface_key: new_key,
        });
    }
}

fn merge_and_prune(mut hyps: Vec<BeamHyp>, limit: usize) -> Vec<BeamHyp> {
    // Sort descending by score so the highest-scoring KV state survives each merge.
    hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut merged: Vec<BeamHyp> = Vec::with_capacity(limit.min(hyps.len()));
    let mut key_to_idx: HashMap<String, usize> = HashMap::with_capacity(limit * 2);

    for h in hyps {
        if let Some(&idx) = key_to_idx.get(&h.surface_key) {
            merged[idx].score = logaddexp(merged[idx].score, h.score);
        } else {
            let idx = merged.len();
            key_to_idx.insert(h.surface_key.clone(), idx);
            merged.push(h);
        }
    }
    merged.sort_by(|a, b| b.score.total_cmp(&a.score));
    merged.truncate(limit);
    merged
}

fn advance_pending_beams(model: &Qwen2BeamModel, hyps: &mut [BeamHyp]) -> Result<(), String> {
    // Step 1 token at a time in batches until every beam's `pending_tokens` is empty.
    loop {
        let active: Vec<usize> = hyps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| (!h.pending_tokens.is_empty()).then_some(i))
            .collect();
        if active.is_empty() {
            break;
        }

        let parents: Vec<&BeamKvCache> = active.iter().map(|&i| hyps[i].kv.as_ref()).collect();
        let next_toks: Vec<u32> = active.iter().map(|&i| hyps[i].pending_tokens[0]).collect();

        let stepped = model
            .step_batch(&parents, &next_toks)
            .map_err(|e| e.to_string())?;

        for (i, (new_kv, new_lps)) in active.into_iter().zip(stepped) {
            let h = &mut hyps[i];
            let was_multi = h.pending_tokens.len() > 1;
            h.pending_tokens.remove(0);
            h.kv = new_kv;
            h.log_probs = new_lps;
            // If there is another token in this multi-token edge, replace the `-1.2` placeholder
            // with its exact conditional log-probability!
            if was_multi && let Some(&next_t) = h.pending_tokens.first() {
                let exact_lp = h.log_probs.get(next_t as usize).copied().unwrap_or(-20.0);
                h.score += exact_lp - (-1.2);
            }
        }
    }
    Ok(())
}

fn has_clean_exact_coverage(
    lower: &str,
    graph: &SyllableGraph,
    index: &TokenPinyinIndex,
    english: bool,
) -> bool {
    let bytes = lower.as_bytes();
    let n = bytes.len();
    let mut reach = vec![false; n + 1];
    reach[0] = true;
    for pos in 0..n {
        if !reach[pos] {
            continue;
        }
        if bytes[pos] == b'\'' {
            reach[pos + 1] = true;
            continue;
        }
        if bytes[pos].is_ascii_digit() {
            let mut e = pos;
            while e < n && bytes[e].is_ascii_digit() {
                e += 1;
            }
            reach[e] = true;
        }
        if let Some(slots) = graph.slots.get(pos) {
            for slot in slots {
                if slot
                    .choices
                    .iter()
                    .any(|c| matches!(c.kind, SlotKind::Exact | SlotKind::Fuzzy | SlotKind::Typo))
                {
                    reach[slot.end] = true;
                }
            }
        }
        if english && bytes[pos].is_ascii_alphabetic() {
            let mut run_end = pos;
            while run_end < n && bytes[run_end].is_ascii_alphabetic() {
                run_end += 1;
            }
            let max_e = run_end.min(pos + index.max_en_len());
            for e in pos + 2..=max_e {
                if index.english_exact(&lower[pos..e]).is_some() {
                    reach[e] = true;
                }
            }
        }
    }
    reach[n]
}

#[allow(clippy::too_many_arguments)]
fn build_span_candidates(
    lower: &str,
    graph: &SyllableGraph,
    index: &TokenPinyinIndex,
    config: &DecoderConfig,
    ctx: &DecodeContext,
    personal: &dyn Personalizer,
    tokenizer: &Tokenizer,
    allow_abbrev: bool,
) -> Vec<Vec<SpanCandidate>> {
    let bytes = lower.as_bytes();
    let n = bytes.len();
    let mut out: Vec<Vec<SpanCandidate>> = vec![Vec::new(); n];
    let mut phrase_buf = Vec::new();

    for start in 0..n {
        let mut spans: Vec<SpanCandidate> = Vec::new();
        let b = bytes[start];

        if b == b'\'' {
            spans.push(SpanCandidate {
                end: start + 1,
                token_ids: Vec::new(),
                surface: String::new(),
                kind: TokenKind::Raw,
                channel_cost: 0.0,
            });
            out[start] = spans;
            continue;
        }

        // 1. Chinese tokens from Syllable Trie.
        if graph.has_slots_at(start) {
            let mut found: HashMap<usize, Vec<SpanCandidate>> = HashMap::new();
            dfs_trie(
                index,
                graph,
                bytes,
                start,
                0,
                index.root(),
                0.0,
                allow_abbrev,
                &mut found,
            );
            for (_end, list) in found {
                // Keep frequency-ordered candidates (already sorted in `TokenPinyinIndex`).
                spans.extend(list.into_iter().take(MAX_EXPAND_PER_EDGE_GROUP * 2));
            }
        }

        // 2. English / developer tokens directly from raw ASCII keys (zero-switch code-switching).
        if config.english && b.is_ascii_alphabetic() {
            let mut run_end = start;
            while run_end < n && bytes[run_end].is_ascii_alphabetic() {
                run_end += 1;
            }
            let max_end = run_end.min(start + index.max_en_len());
            for e in start + 2..=max_end {
                let slice = &lower[start..e];
                if let Some(entry) = index.english_exact(slice) {
                    // Unambiguous English (e.g. "review", "rust", "github", "pr", "bug") gets 0
                    // collision cost; Pinyin-colliding words ("demo", "ci", "ai") get a soft prior.
                    let collision = match entry.pinyin_collision {
                        None => 0.0,
                        Some(1) => 4.2,
                        Some(_) => 2.2,
                    };
                    // Small penalty for splitting an ASCII word mid-run when the full word isn't over.
                    for var in &entry.variants {
                        spans.push(SpanCandidate {
                            end: e,
                            token_ids: var.clone(),
                            surface: entry.surface.clone(),
                            kind: TokenKind::English,
                            channel_cost: collision,
                        });
                    }
                }
            }
        }

        // 3. Digit runs.
        if b.is_ascii_digit() {
            let mut end = start;
            while end < n && bytes[end].is_ascii_digit() {
                end += 1;
            }
            let s = &lower[start..end];
            if let Ok(enc) = tokenizer.encode(s, false)
                && !enc.get_ids().is_empty()
            {
                spans.push(SpanCandidate {
                    end,
                    token_ids: enc.get_ids().to_vec(),
                    surface: s.to_owned(),
                    kind: TokenKind::Digits,
                    channel_cost: 0.5,
                });
            }
        }

        // 4. User-taught phrases from the 4-layer deterministic profile.
        let max_user = personal.max_phrase_key_len().min(n - start);
        for e in start + 1..=start + max_user {
            phrase_buf.clear();
            personal.phrases_for_key(&lower[start..e], ctx, &mut phrase_buf);
            for surface in phrase_buf.drain(..) {
                if let Ok(enc) = tokenizer.encode(surface.as_str(), false)
                    && !enc.get_ids().is_empty()
                    && enc.get_ids().len() <= 6
                {
                    spans.push(SpanCandidate {
                        end: e,
                        token_ids: enc.get_ids().to_vec(),
                        surface,
                        kind: TokenKind::User,
                        channel_cost: 0.0,
                    });
                }
            }
        }

        // 5. Fallback if nothing matched at `start` (e.g. unknown English word or typo).
        if spans.is_empty()
            && let Ok(enc) = tokenizer.encode(&lower[start..start + 1], false)
            && !enc.get_ids().is_empty()
        {
            spans.push(SpanCandidate {
                end: start + 1,
                token_ids: enc.get_ids().to_vec(),
                surface: lower[start..start + 1].to_owned(),
                kind: TokenKind::Raw,
                channel_cost: 12.0,
            });
        }

        // Filter out empty token_ids (apostrophe separator handled via skipping in DFS).
        spans.retain(|s| !s.token_ids.is_empty());
        out[start] = spans;
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn dfs_trie(
    index: &TokenPinyinIndex,
    graph: &SyllableGraph,
    bytes: &[u8],
    pos: usize,
    depth: usize,
    node: usize,
    pen: f32,
    allow_abbrev: bool,
    found: &mut HashMap<usize, Vec<SpanCandidate>>,
) {
    let Some(slots) = graph.slots.get(pos) else {
        return;
    };
    for slot in slots {
        for choice in &slot.choices {
            if !allow_abbrev && matches!(choice.kind, SlotKind::Abbrev | SlotKind::Prefix) {
                continue;
            }
            let new_pen = pen + choice.penalty;
            if new_pen > MAX_PHONETIC_PENALTY {
                continue;
            }
            let extra_kind_pen = match choice.kind {
                SlotKind::Exact => 0.0,
                SlotKind::Prefix => 1.5,
                SlotKind::Abbrev => 2.5,
                SlotKind::Fuzzy => 0.6,
                SlotKind::Typo => 1.8,
            };
            let Some(child) = index.child(node, choice.syl) else {
                continue;
            };
            let edges = index.edges(child);
            if !edges.is_empty() {
                let bucket = found.entry(slot.end).or_default();
                let limit = if depth == 0 { 48 } else { 24 };
                for ve in edges.iter().take(limit) {
                    bucket.push(SpanCandidate {
                        end: slot.end,
                        token_ids: ve.token_ids.clone(),
                        surface: ve.surface.clone(),
                        kind: TokenKind::Chinese,
                        channel_cost: new_pen + extra_kind_pen + ve.prior_penalty,
                    });
                }
            }
            if depth + 1 < MAX_CHINESE_SYLLABLES {
                let mut next = slot.end;
                while next < bytes.len() && bytes[next] == b'\'' {
                    next += 1;
                }
                if next < bytes.len() {
                    dfs_trie(
                        index,
                        graph,
                        bytes,
                        next,
                        depth + 1,
                        child,
                        new_pen,
                        allow_abbrev,
                        found,
                    );
                }
            }
        }
    }
}
