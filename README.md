# Koto

A minimalist, 100% offline macOS bilingual Pinyin Input Method Editor (IME) for Apple Silicon,
written in **Rust + Swift 6 (`InputMethodKit`)**.

```text
bangworeviewzhegepr        → 帮我 review 这个 PR
yongrustxieyigedemo        → 用 Rust 写一个 demo
wsm                        → 为什么
jintianxiawusandiankaihui  → 今天下午三点开会
k8sjiqunguale              → K8s 集群挂了
zaimacosshangceshi         → 在 macOS 上测试
```

## Philosophy

Most neural IME experiments accumulate massive complexity (custom GPU shaders, voice pipelines,
rewrite LLMs, on-device LoRA training). **Koto** takes the opposite path: *minimum viable
complexity, maximum daily-driver utility.*

- **Zero-switch bilingual typing** — Chinese Pinyin and English in one continuous key stream, one
  lattice, with Pangu spacing and canonical technical casing (`GitHub`, `macOS`, `K8s`, `PR`).
- **Deterministic personal style evolution** — no fine-tuning: four transparent SQLite layers
  (recency-decayed unigrams, personal bigrams, per-app affinity, correction memory) that you can
  list, edit, export and delete.
- **No hand-written Metal shaders** — the default engine runs in ~0.1–0.3 ms on one CPU core; an
  optional neural reranker plugs in through a narrow trait backed by off-the-shelf `candle`.
- **Offline & private** — zero network calls, zero telemetry, keystrokes are never seen while
  macOS hardware secure input (`IsSecureEventInputEnabled()`, i.e. password fields) is on.

Non-goals (by design): voice input, translation / rewriting / chat LLMs, custom GPU kernels,
on-device training, multi-tier model cascades, iOS. See [`DESIGN.md`](DESIGN.md).

## Benchmarks (verified)

`cargo run --release -p koto-cli -- bench` on an Apple M3 Pro (release build, 116 hand-curated
cases × 20 timed decodes each; see [`benchmarks/`](benchmarks/README.md)):

| configuration              | Acc@1  | Hit@3  | p50    | p95    |
|----------------------------|--------|--------|--------|--------|
| Lattice                    | 88.8%  | 95.7%  | 132 µs | 348 µs |
| Lattice + Profile (trained)| 88.8%  | 95.7%  | 138 µs | 324 µs |
| Lattice + Reranker (noop)  | 88.8%  | 95.7%  | 121 µs | 302 µs |

Acc@1 by category: Shuangpin 13/13 · typo 6/6 · partial input 4/4 · full-Pinyin sentences 37/40 ·
bilingual mixed 30/35 · Jianpin 9/12 · fuzzy 4/6. The remaining misses are honest lattice
ambiguities (e.g. `mt` → 每天 instead of 明天, `ninshuodedui` → 您说的对 instead of 说得对) — exactly
what the personal profile is for. Latency varies a few tens of µs between runs.

**Personalization (4-layer profile, taught through the real session state machine):**

| probe (app)                       | before                | after                 |
|-----------------------------------|-----------------------|-----------------------|
| `shishi` (WeChat, then Notes)     | 实施                  | **事实**              |
| `ci` (VS Code)                    | 此                    | **CI**                |
| `ci` (WeChat — isolation)         | 此                    | 此                    |
| `ping` (Ghostty)                  | 平                    | **ping**              |
| `ping` (WeChat — isolation)       | 平                    | 平                    |
| `flaky` (new word, Slack)         | 法拉可以              | **flaky**             |
| `zhegetestyoudianflaky` (Notes)   | 这个 test 有点法拉可以 | **这个 test 有点 flaky** |
| `shiyan` (backspace & retype)     | 实验                  | **试验**              |
| `jiekou` / `zhegejiekouyoubug` (Cursor) | 借口 / 这个借口有 bug | **接口 / 这个接口有 bug** |
| `创建 │ shili` (left context)     | 实力                  | **实例**              |

Result: **10/10 promoted to #1, 2/2 cross-app isolation kept, 0 regressions** on the general
suite with the trained profile (Acc@1 88.8% → 88.8%, no Top-1 changed).

**External Unseen PK Suite (`benchmarks/pk_cn_en_100.tsv`: 80 unseen Chinese + 20 CN/EN mixed sentences, Apple M3 Pro):**

| Engine (zero custom `.metal` shaders) | Overall (100) | Chinese (80) | CN/EN Mix (20) | Hit@3 | Char Acc | p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| Koto Lattice (CPU, zero model) | 43.0% | 43.8% | 40.0% | 56.0% | 86.48% | 0.6 / 1.3 ms |
| **Koto Neural Beam (`Qwen2.5-0.5B Q4_K_M`, stock `candle` Metal)** | **80.0%–82.0%** | **77.5%–80.0%** | **90.0%** | **84.0%–85.0%** | **95.34%–95.61%** | **499 / 979 ms** |

*(On the 40 everyday/workplace/homophone Chinese sentences in the PK suite, Neural Beam scores **95.0% Acc@1**; run `swift scripts/pk_wetype.swift && python3 scripts/pk_compare.py --neural` locally to benchmark head-to-head against WeType.)*

## Architecture

```text
keys ─► phonetics ─► syllable graph (Full Pinyin · Jianpin · Shuangpin · fuzzy · typo)
                         │
        lexicon ─────────┤  DFS over the zero-copy Chinese lexicon (350k entries / 344k words)
        en_tech ─────────┤  English/tech tokens matched directly on raw keys (canonical casing)
        profile ─────────┤  user-taught phrases + unigram / app / correction bonuses
                         ▼
        decoder: k-best Viterbi over one bilingual lattice
                 (unigram costs + 627k HanLP word bigrams + personal bigrams) → Pangu join
                         ▼
        reranker (optional, NeuralReranker trait) ─► core::Session ─► ffi (C ABI) ─► Koto.app
```

| crate | role |
|-------|------|
| [`crates/phonetics`](crates/phonetics) | 412-syllable inventory, segmentation graph, Jianpin, Shuangpin (Xiaohe, Ziranma, Microsoft), fuzzy pairs (`z/zh c/ch s/sh l/n in/ing en/eng`), bounded QWERTY typos (transposition, doubled key, neighbour key) |
| [`crates/lexicon`](crates/lexicon) | base Chinese lexicon + word-bigram table compiled by `build.rs` into a compact little-endian blob embedded with `include_bytes!` and read in place (O(1) startup); curated English/developer vocabulary; `dict-build` sources |
| [`crates/profile`](crates/profile) | SQLite (WAL) 4-layer personal model mirrored in memory: `user_unigrams` (score = Σ e^(−λ·age), 30-day half-life), `user_bigrams`, `app_word_affinity` (+ built-in code/chat app style), `user_corrections` (key, left context, app) |
| [`crates/decoder`](crates/decoder) | single-track zero-switch lattice decoder, k-best Viterbi, Pangu spacing, candidate list (sentences → words → literal) |
| [`crates/reranker`](crates/reranker) | `NeuralReranker` trait, `NoopReranker` default, optional `CandleReranker` (GGUF, Metal via candle's stock kernels) behind `--features neural-candle` |
| [`crates/core`](crates/core) | engine + session state machine: Shift-tap `中`/`En`, uppercase-initial direct English, punctuation mapping (digit-aware), paging, partial selection, explicit and implicit (backspace-and-retype) correction learning, `bundle_id` tracking |
| [`crates/ffi`](crates/ffi) | thin `catch_unwind`-guarded C ABI → `libkoto_ffi.a` + [`include/koto_ffi.h`](crates/ffi/include/koto_ffi.h) |
| [`apps/cli`](apps/cli) | `koto decode · repl · profile · bench · dict-build` |
| [`macos/`](macos) | Swift 6 InputMethodKit host: single-row candidate bar, `[中]`/`[En]` indicator, secure-input bypass, host `bundle_id` forwarding, `Scripts/register_ime.swift` |

## Build & test

Requirements: Rust (stable, edition 2024) and the Xcode Command Line Tools (Swift 6).

```sh
make fmt-check lint test   # cargo fmt --check · clippy -D warnings · cargo test --workspace
make bench                 # cargo run --release -p koto-cli -- bench
make build-macos           # dist/Koto.app (ad-hoc signed, verified with codesign --verify --strict)
```

The default workspace build has no model downloads and no GPU code. To enable local Pinyin-constrained
neural beam search (stock `candle` Metal, zero custom `.metal` shaders):

```sh
cargo build --release -p koto-cli --features neural-candle
./target/release/koto decode --neural bangworeviewzhegepr zaoshangqilaixianheyibeiwenshui
make install-macos-neural   # builds Koto.app with neural-candle (auto-loads ~/Library/Application Support/Koto/models/)
```

## Install the input method

```sh
make install-macos          # build, copy to ~/Library/Input Methods/Koto.app, register + enable
make install-macos SELECT=1 # …and switch to Koto right away
```

Then pick **Koto 拼音** from the input menu (or add it once under *System Settings → Keyboard →
Input Sources → + → Chinese, Simplified* — recent macOS versions may require this one manual step
for third-party input methods). Re-running `make install-macos` replaces the running build;
`make uninstall-macos` removes it.

Keys: type Pinyin/English freely · `Space` commits the highlighted candidate · `1`–`9` pick ·
`←`/`→` move · `-`/`=` or `↑`/`↓` page · `Enter` commits the raw keys · `Esc` cancels ·
**tap Left/Right Shift** toggles `中`/`En` (committing the composition as typed) · a word starting
with an **uppercase letter** is typed literally (with English completions offered).

Optional `~/Library/Application Support/Koto/config.txt`:

```text
scheme = full        # full | xiaohe | ziranma | microsoft
fuzzy = none         # all | none | z,c,s,l,in,en
typo = false
pangu = true
page_size = 9
learn = true
```

## CLI

```sh
koto decode bangworeviewzhegepr wsm               # ranked candidates
koto decode -v --scheme xiaohe nihcvsgo           # token breakdown + µs timing
koto decode --fuzzy all --typo zongguo nihoa
koto decode --bundle-id com.microsoft.VSCode ci   # per-app style
koto repl                                         # drive a real session; picks are learned
koto profile stats                                # row counts per layer
koto profile list --table corrections --limit 20
koto profile forget 事实                          # delete everything mentioning a word
koto profile export backup.json && koto profile import backup.json
koto bench -v --json report.json
koto dict-build --jieba dict.txt --phrases large_pinyin.txt --chars pinyin.txt \
                --bigrams CoreNatureDictionary.ngram.txt   # regenerate crates/lexicon/data
```

All `koto` commands use `~/Library/Application Support/Koto/profile.db` unless `--profile PATH`
or `--no-profile` is given; `decode` never writes to the profile.

## Data & licenses

Koto is MIT licensed ([`LICENSE-MIT`](LICENSE-MIT)). The base lexicon is derived from jieba
(MIT), mozillazg pinyin-data and phrase-pinyin-data (MIT) and HanLP's word-bigram statistics
(Apache-2.0); `koto dict-build` reproduces the committed data byte-for-byte. See [`NOTICE`](NOTICE).

## Known limitations (v0.1)

- The language model is a unigram + word-bigram lattice from news-style corpora; colloquial
  phrases and some Jianpin abbreviations rank below newswire words until the profile learns them.
- The macOS bundle is built, signed and verified by `make build-macos`, but interactive IMK
  behaviour (candidate window placement in every host app, Shift-tap detection) has no automated
  UI tests yet. The input source has no custom icon (it uses the `拼` text label).
- The binary embeds the full lexicon (~20 MB).
