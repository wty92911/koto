# Koto Architecture & First-Principles Design (`v0.1`)

## 1. Product Goal

Build a lean, rock-solid, 100% offline macOS Chinese-English mixed-typing Pinyin IME (`Koto.app`) written in **Rust + Swift 6 (`InputMethodKit`)**.

## 2. Explicit Non-Goals (Strictly Excluded)

Do **not** add any of the following to `koto`:
- ❌ Voice input / ASR / VAD / microphone permissions
- ❌ Text rewriting / translation / chat LLM features
- ❌ Hand-written Metal compute shaders (`.metal` files, custom GPU kernels)
- ❌ On-device LoRA training / nightly fine-tuning / Python training scripts / papers
- ❌ Multi-tier model cascades (`Tier-2`), `EAGLE` continuation heads, or iOS targets

## 3. Core Technical Pillars

### Pillar A: Deterministic Phonetics & Zero-Switch Bilingual Lattice (`crates/phonetics`, `crates/lexicon`, `crates/decoder`)
- **Pinyin Input Schemes**: Full Pinyin, Jianpin initials (`wsm` → `为什么`), Shuangpin (Xiaohe, Ziranma, Microsoft), configurable fuzzy phonology (`z/zh`, `c/ch`, `s/sh`, `l/n`, `in/ing`, `en/eng`), and bounded QWERTY typo tolerance (adjacent swap & common slip).
- **Zero-Switch Mixed Chinese-English Decoding**:
  - Single-track Viterbi / Beam Lattice over mixed Chinese Pinyin syllables and English words/abbreviations (`bangworeviewzhegepr` → `帮我 review 这个 PR`, `yongrustxieyigedemo` → `用 Rust 写一个 demo`).
  - Uppercase leading letter enters direct English token; Left/Right `Shift` toggles inline `En` mode; automatic Pangu spacing between CJK and Latin/digits (configurable); canonical technical casing table (`github` → `GitHub`, `macos` → `macOS`, `pr` → `PR`, `rust` → `Rust`, `k8s` → `K8s`, etc.).
- **Rich Real-World Lexicon**:
  - Ship a real, permissive open-source Chinese + English/tech base lexicon compiled into a fast binary or zero-copy mmap format (with clean attribution in `NOTICE`), NOT a toy 50-word demo list.

### Pillar B: Deterministic Personal Style Evolution (`crates/profile`, SQLite WAL)
Replaces fragile on-device LoRA fine-tuning with **4 transparent, instant, zero-forgetting deterministic mechanisms** stored in `~/Library/Application Support/Koto/profile.db`:
1. **Exponential Recency-Decayed Unigram (`user_unigrams`)**:
   - Tracks user-committed words and mixed phrases (`score = freq * exp(-lambda * age_days)`), boosting recent frequent terms immediately while smoothly decaying stale ones.
2. **Personal Context Bigram (`user_bigrams`)**:
   - Records `(prev_token, curr_token)` transitions so personal phrasing habits (e.g. `"跑一下" → "bench"`, `"提交" → "PR"`) receive direct log-prob bonuses on Lattice edges.
3. **Per-App Style Affinity (`app_word_affinity`)**:
   - Uses the active macOS host app's `bundle_id` (e.g., `com.todesktop.*` / `Cursor`, `com.mitchellh.ghostty`, `Terminal` vs `com.tencent.xinWeChat`) to apply context-specific style boosts — automatically favoring English technical terms in IDEs/terminals and natural Chinese prose in chat apps, with **zero LoRA training**.
4. **Implicit Correction Memory (`user_corrections`)**:
   - When the user picks a non-Top-1 candidate or backspaces immediately after committing and re-types a different surface for the same Pinyin span, records `(pinyin_key, left_ctx, surface)` and boosts it so the next occurrence promotes directly to `#1`.
5. **Full Transparency via CLI**:
   - `koto profile stats | list | forget <word> | export | import` lets the user inspect, edit, or delete any learned entry at any time.

### Pillar C: Clean Pluggable Neural Reranker (`crates/reranker`, Zero Custom Metal)
- Define a narrow trait:
  ```rust
  pub trait NeuralReranker: Send + Sync {
      fn name(&self) -> &str;
      fn rerank(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32>;
  }
  ```
- **Default implementation (`NoopReranker`)**: Zero model download, `< 1 ms` CPU latency, daily-usable immediately.
- **Optional off-the-shelf Metal backend (`--features neural-candle`)**: Uses HuggingFace `candle` (`candle-core` + `candle-transformers` with `metal` feature, pure Rust, zero hand-written `.metal` shaders) to load standard quantized GGUF small LMs (e.g. `Qwen2.5-0.5B` / `Qwen3-0.6B` Q4) for optional Top-K candidate reranking.
- **Empirical Bench CLI (`koto bench`)**: Evaluates accuracy (`Acc@1`, `Hit@3`) and latency (`p50`/`p95`) on a curated bilingual mixed-typing test suite, comparing `Lattice` vs `Lattice + Profile` vs `Lattice + NeuralReranker`.

### Pillar D: Lean Native macOS Host (`crates/ffi`, `macos/`)
- Thin C ABI (`crates/ffi`) exposing session lifecycle, keystroke handling, candidate list, commit/backspace feedback, active `bundle_id`, and `En`/`中` mode toggle.
- Native Swift 6 `InputMethodKit` app (`Koto.app`) with:
  - Clean single-row horizontal candidate bar (zero flicker, screen-edge clamped)
  - Hardware `IsSecureEventInputEnabled()` password-field bypass
  - One-command build & local install: `make install-macos` → `~/Library/Input Methods/Koto.app` + automatic registration script.

## 4. Workspace Layout

```text
koto/
├── Cargo.toml
├── Makefile
├── DESIGN.md
├── NOTICE
├── crates/
│   ├── phonetics/   # Pinyin segmentation, Shuangpin, Jianpin, fuzzy, typo
│   ├── lexicon/     # Base CN + EN/tech lexicon & fast binary lookup
│   ├── profile/     # SQLite WAL 4-layer deterministic personal style evolution
│   ├── decoder/     # Zero-switch bilingual Viterbi/Beam Lattice decoder + Pangu spacing
│   ├── reranker/    # Pluggable NeuralReranker trait (Noop + optional candle-metal GGUF)
│   ├── core/        # Session state machine, Shift toggle, backspace correction detection
│   └── ffi/         # Narrow C ABI for Swift 6 macOS InputMethodKit
├── apps/
│   └── cli/         # `koto` CLI: decode, interactive repl, profile, bench, dict-build
├── benchmarks/      # Bilingual mixed-typing & personalization evaluation suite
└── macos/           # Swift 6 InputMethodKit host (`Koto.app`) + register/install scripts
```
