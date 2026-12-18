#!/usr/bin/env python3
"""
Side-by-side PK scorer: Koto vs WeType on benchmarks/pk_cn_en_100.tsv.

Usage:
  python3 scripts/pk_compare.py [--suite benchmarks/pk_cn_en_100.tsv] [--wetype benchmarks/wetype_results.tsv]
"""
import argparse
import pathlib
import subprocess
import sys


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


def char_acc(preds, refs):
    """1 - sum(edit_dist) / sum(len(ref))"""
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

    tot_ed = sum(ed(norm(p), norm(r)) for p, r in zip(preds, refs))
    tot_len = max(1, sum(len(norm(r)) for r in refs))
    return max(0.0, 1.0 - tot_ed / tot_len) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="benchmarks/pk_cn_en_100.tsv")
    ap.add_argument("--wetype", default="benchmarks/wetype_results.tsv")
    ap.add_argument("--koto", default="target/release/koto")
    ap.add_argument("--model", default=None, help="Optional GGUF model path for Koto neural reranker")
    ap.add_argument("--tokenizer", default=None, help="Optional tokenizer.json for Koto neural reranker")
    args = ap.parse_args()

    cases = []
    with open(args.suite, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip() or ln.startswith("#"):
                continue
            cases.append(ln.rstrip("\n").split("\t"))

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

    koto_top1, koto_top3, refs, cats = [], [], [], []
    for rid, cat, keys, exp in cases:
        cmd = [args.koto, "decode", "--no-profile", "-n", "3", keys]
        if args.model:
            cmd += ["--model", args.model]
        if args.tokenizer:
            cmd += ["--tokenizer", args.tokenizer]
        out = subprocess.check_output(cmd, text=True)
        cands = [
            ln.strip().split(". ", 1)[1].strip()
            for ln in out.splitlines()
            if ". " in ln.strip() and ln.strip()[0].isdigit()
        ]
        koto_top1.append(cands[0] if cands else "")
        koto_top3.append(cands[:3])
        refs.append(exp)
        cats.append(cat)

    def summarize(label, preds):
        all_ok = sum(norm(p) == norm(r) for p, r in zip(preds, refs))
        cn_idx = [i for i, c in enumerate(cats) if c.startswith("cn_")]
        mx_idx = [i for i, c in enumerate(cats) if not c.startswith("cn_")]
        cn_ok = sum(norm(preds[i]) == norm(refs[i]) for i in cn_idx)
        mx_ok = sum(norm(preds[i]) == norm(refs[i]) for i in mx_idx)
        ca = char_acc(preds, refs)
        print(
            f"| {label:22s} | {all_ok:3d}/{len(refs)} ({all_ok/len(refs)*100:5.1f}%) "
            f"| {cn_ok:2d}/{len(cn_idx)} ({cn_ok/max(1,len(cn_idx))*100:5.1f}%) "
            f"| {mx_ok:2d}/{len(mx_idx)} ({mx_ok/max(1,len(mx_idx))*100:5.1f}%) "
            f"| {ca:5.2f}% |"
        )

    print("| Engine                 | Overall (100)  | Chinese (80)  | CN/EN Mix (20) | Char Acc |")
    print("| :---                   | ---:           | ---:          | ---:           | ---:     |")
    summarize("Koto", koto_top1)

    if wetype_map:
        wt_preds = [wetype_map.get(c[0], "") for c in cases]
        summarize("WeType (微信输入法)", wt_preds)
        koto_only = []
        wt_only = []
        both_wrong = []
        for (rid, cat, keys, exp), kp, wp_s in zip(cases, koto_top1, wt_preds):
            kh = norm(kp) == norm(exp)
            wh = norm(wp_s) == norm(exp)
            if kh and not wh:
                koto_only.append((rid, cat, exp, kp, wp_s))
            elif wh and not kh:
                wt_only.append((rid, cat, exp, kp, wp_s))
            elif not kh and not wh:
                both_wrong.append((rid, cat, exp, kp, wp_s))
        print(f"\nHead-to-Head: Koto wins={len(koto_only)}, WeType wins={len(wt_only)}, Both wrong={len(both_wrong)}")
        if koto_only:
            print("\nKoto beats WeType (first 8):")
            for r in koto_only[:8]:
                print(f"  #{r[0]} [{r[1]}] exp={r[2]} | koto={r[3]} | wetype={r[4]}")
        if wt_only:
            print("\nWeType beats Koto (first 12):")
            for r in wt_only[:12]:
                print(f"  #{r[0]} [{r[1]}] exp={r[2]} | koto={r[3]} | wetype={r[4]}")
    else:
        print("\n(WeType results not found yet. Run: swift scripts/pk_wetype.swift)")


if __name__ == "__main__":
    main()
