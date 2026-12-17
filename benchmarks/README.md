# Koto benchmarks

`koto bench` (or `make bench`) runs both suites in this directory. They are embedded in the binary,
so the command works from any directory; pass `--suite` / `--personal` to use other files and
`--json report.json` for a machine-readable report.

## `mixed_suite.tsv` — general accuracy & latency

Hand-curated, 116 cases: bilingual mixed typing, pure Pinyin sentences, Jianpin, in-progress
(partial) input, Shuangpin (Xiaohe / Ziranma / Microsoft), fuzzy phonology and typo tolerance.

```
category <TAB> scheme <TAB> options <TAB> input <TAB> expected
mixed      full     -      bangworeviewzhegepr   帮我 review 这个 PR
shuangpin  xiaohe   -      nihc                   你好
typo       full     typo   nihoa                  你好
```

* `Acc@1` — the first candidate equals `expected` exactly (including Pangu spacing).
* `Hit@3` — `expected` is among the first three candidates.
* Latency — every case is decoded once to warm up, then timed `--repeat` times (default 20);
  `p50` / `p95` / `max` are over all timed decodes (full lattice build + k-best search per call).

The suite was written before tuning and deliberately keeps genuinely ambiguous cases
(`mt` → 明天 vs 每天, `nh` → 你好, `ninshuodedui` → 说得对 vs 说的对); misses are listed with `-v`.

## `personalization.tsv` — deterministic profile evolution

Rows run **in order through the real `Session` state machine** on a fresh in-memory profile:

| kind     | meaning |
|----------|---------|
| `teach`  | type `input` in app `bundle`, pick `target` from the candidate list (explicit non-Top-1 choice) |
| `retype` | commit Top-1, Backspace it in the host, re-type the same keys and pick `target` (implicit correction) |
| `probe`  | afterwards, the Top-1 for `input` in `bundle` (with optional left context) must be `expected` |

Probes whose expected value equals the untrained Top-1 are **isolation checks**: a term taught in
VS Code or a terminal must not leak into WeChat. Finally the whole general suite is re-run with the
trained profile and every case whose Top-1 changed from correct to incorrect is reported as a
regression. The command exits non-zero if any promotion, isolation or regression check fails.
