#!/usr/bin/env python3
"""
Side-by-side PK scorer: Koto (Lattice & Neural Beam) vs WeType on benchmarks/pk_cn_en_100.tsv.

Usage:
  python3 scripts/pk_compare.py [--suite benchmarks/pk_cn_en_100.tsv] [--wetype benchmarks/wetype_results.tsv] [--neural]
"""
import argparse
import json
import pathlib
import statistics
import subprocess


def norm(s: str) -> str:
    return (
        s.replace(" ", "")
        .lower()
        .replace("其它", "其他")
        .replace("她", "他")
        .replace("它", "他")
        .replace("地", "的")
        .replace("得", "的")
    )


def matches_ref(pred: str, ref: str) -> bool:
    np = norm(pred)
    return any(np == norm(alt) for alt in ref.split("|"))


def char_acc(preds, refs):
    def ed(a, b):
        dp = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            prev = dp[0]
            dp[0] = i
            for j, cb in enumerate(b, 1):
                cur = dp[j]
                dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
                prev = cur
        return dp[-1]

    tot_ed = sum(min(ed(norm(p), norm(alt)) for alt in r.split("|")) for p, r in zip(preds, refs))
    tot_len = max(1, sum(len(norm(r.split("|")[0])) for r in refs))
    return max(0.0, 1.0 - tot_ed / tot_len) * 100.0


def run_koto_batch(koto_bin, keys_list, neural=False, model=None, tokenizer=None):
    cmd = [koto_bin, "decode", "--no-profile", "--json", "-n", "5"]
    if neural:
        cmd.append("--neural")
    if model:
        cmd += ["--model", model]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    cmd.extend(keys_list)
    raw = subprocess.check_output(cmd, text=True)
    items = json.loads(raw)
    top1, top3, ms_list = [], [], []
    for it in items:
        cands = [c["text"] for c in it["candidates"]]
        top1.append(cands[0] if cands else "")
        top3.append(cands[:3])
        ms_list.append(it["micros"] / 1000.0)
    return top1, top3, ms_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="benchmarks/pk_cn_en_100.tsv")
    ap.add_argument("--wetype", default="benchmarks/wetype_results.tsv")
    ap.add_argument("--koto", default="target/release/koto")
    ap.add_argument("--neural", action="store_true", help="Also run Koto with --neural (Qwen2.5-0.5B Metal)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args()

    cases = []
    with open(args.suite, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip() or ln.startswith("#"):
                continue
            cases.append(ln.rstrip("\n").split("\t"))

    keys = [c[2] for c in cases]
    refs = [c[3] for c in cases]
    cats = [c[1] for c in cases]

    lat_top1, lat_top3, lat_ms = run_koto_batch(args.koto, keys, neural=False)

    neu_top1 = neu_top3 = neu_ms = None
    if args.neural or args.model:
        neu_top1, neu_top3, neu_ms = run_koto_batch(
            args.koto, keys, neural=args.neural, model=args.model, tokenizer=args.tokenizer
        )

    wetype_map = {}
    wp = pathlib.Path(args.wetype)
    if wp.exists():
        with wp.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip() or ln.startswith("#"):
                    continue
                parts = ln.rstrip("\n").split("\t")
                if len(parts) >= 5:
                    wetype_map[parts[0]] = parts[4]

    def summarize(label, preds, top3s=None, ms_list=None):
        all_ok = sum(matches_ref(p, r) for p, r in zip(preds, refs))
        cn_idx = [i for i, c in enumerate(cats) if c.startswith("cn_")]
        mx_idx = [i for i, c in enumerate(cats) if not c.startswith("cn_")]
        cn_ok = sum(matches_ref(preds[i], refs[i]) for i in cn_idx)
        mx_ok = sum(matches_ref(preds[i], refs[i]) for i in mx_idx)
        ca = char_acc(preds, refs)
        h3_str = "-"
        if top3s is not None:
            h3 = sum(any(matches_ref(c, r) for c in cs) for cs, r in zip(top3s, refs))
            h3_str = f"{h3/len(refs)*100:5.1f}%"
        lat_str = "-"
        if ms_list:
            s = sorted(ms_list)
            p50 = statistics.median(s)
            p95 = s[int(len(s) * 0.95)]
            lat_str = f"{p50:5.1f} / {p95:5.1f} ms"
        print(
            f"| {label:24s} | {all_ok:3d}/{len(refs)} ({all_ok/len(refs)*100:5.1f}%) "
            f"| {cn_ok:2d}/{len(cn_idx)} ({cn_ok/max(1,len(cn_idx))*100:5.1f}%) "
            f"| {mx_ok:2d}/{len(mx_idx)} ({mx_ok/max(1,len(mx_idx))*100:5.1f}%) "
            f"| {h3_str:6s} | {ca:5.2f}% | {lat_str:16s} |"
        )

    print("| Engine                   | Overall (100)  | Chinese (80)  | CN/EN Mix (20) | Hit@3  | CharAcc | p50 / p95        |")
    print("| :---                     | ---:           | ---:          | ---:           | ---:   | ---:    | ---:             |")
    summarize("Koto (Lattice)", lat_top1, lat_top3, lat_ms)
    if neu_top1 is not None:
        summarize("Koto (Neural Beam)", neu_top1, neu_top3, neu_ms)

    primary = neu_top1 if neu_top1 is not None else lat_top1
    if wetype_map:
        wt_preds = [wetype_map.get(c[0], "") for c in cases]
        summarize("WeType (微信输入法)", wt_preds)
        koto_only, wt_only, both_wrong = [], [], []
        for (rid, cat, _k, exp), kp, wp_s in zip(cases, primary, wt_preds):
            kh = matches_ref(kp, exp)
            wh = matches_ref(wp_s, exp)
            if kh and not wh:
                koto_only.append((rid, cat, exp, kp, wp_s))
            elif wh and not kh:
                wt_only.append((rid, cat, exp, kp, wp_s))
            elif not kh and not wh:
                both_wrong.append((rid, cat, exp, kp, wp_s))
        print(f"\nHead-to-Head: Koto wins={len(koto_only)}, WeType wins={len(wt_only)}, Both wrong={len(both_wrong)}")
        if koto_only:
            print("\nKoto beats WeType (first 10):")
            for r in koto_only[:10]:
                print(f"  #{r[0]} [{r[1]}] exp={r[2]} | koto={r[3]} | wetype={r[4]}")
        if wt_only:
            print("\nWeType beats Koto (first 12):")
            for r in wt_only[:12]:
                print(f"  #{r[0]} [{r[1]}] exp={r[2]} | koto={r[3]} | wetype={r[4]}")
    elif neu_top1 is not None:
        misses = [(c[0], c[1], c[2], c[3], p) for c, p in zip(cases, neu_top1) if not matches_ref(p, c[3])]
        print(f"\nNeural misses ({len(misses)}/{len(cases)}), first 15:")
        for m in misses[:15]:
            print(f"  #{m[0]} [{m[1]}] {m[2]} -> exp={m[3]} | got={m[4]}")


if __name__ == "__main__":
    main()
