# Koto

A minimalist, 100% offline macOS bilingual Pinyin Input Method Editor (IME) designed from first principles for Apple Silicon.

## Philosophy

Most modern neural IME experiments accumulate massive complexity (custom GPU shaders, multi-stage voice pipelines, rewrite LLMs, on-device LoRA training). **Koto** takes the opposite path: **minimum viable complexity, maximum daily-driver utility.**

- **Zero-Switch Bilingual Mixed Typing**: Type Chinese Pinyin and English seamlessly in one continuous stream (`bangworeviewzhegepr` → `帮我 review 这个 PR`), with automatic Pangu spacing and technical casing preservation (`GitHub`, `macOS`, `Rust`, `PR`).
- **Deterministic Personal Style Evolution (Zero Training / Zero Forgetting)**: Instead of fragile on-device LoRA fine-tuning, Koto evolves your personal vocabulary and phrasing via a transparent, inspectable 4-layer SQLite engine (recency-decayed unigrams, personal bigrams, per-app Bundle ID affinity, and implicit backspace correction memory).
- **No Hand-Written Metal Shaders**: The default core runs sub-millisecond on CPU; optional neural reranking plugs in through a clean `NeuralReranker` trait backed by standard off-the-shelf runtimes (`candle` Metal GGUF) — benchmarked head-to-head against the deterministic lattice before you even turn it on.
- **100% Offline & Privacy-First**: Zero network calls, zero telemetry, automatic hardware `IsSecureEventInputEnabled()` bypass for password fields.

## Architecture Overview

See [`DESIGN.md`](DESIGN.md) for the full first-principles architecture specification, non-goals, and personal evolution design.

## License

MIT (see [`LICENSE-MIT`](LICENSE-MIT)).
