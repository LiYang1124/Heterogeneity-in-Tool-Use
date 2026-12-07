#!/usr/bin/env python3
"""Summarize sft_mcpnat result jsonl files: read-after-set rate and answer accuracy.

Usage: analyze_mcpnat.py FILE [FILE ...]
       analyze_mcpnat.py --fisher FILE
"""
import json
import sys
from collections import defaultdict

CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]


def load(fn):
    return [json.loads(line) for line in open(fn) if line.strip()]


def first_run(rows):
    """Keep only the first contiguous run per arm.

    Drivers that were relaunched append a second complete run under the same
    arm name (this happened to the 3B matched-loss file).  Every run is written
    cell-major (pos -> neg -> sil), so wrapping back to pos_honest after
    sil_buggy marks the start of a new run.
    """
    out, cur, prev, done = [], {}, {}, set()
    for r in rows:
        a = r.get("arm")
        if a in done:
            continue
        if a in cur and r.get("cell") == "pos_honest" and prev.get(a) == "sil_buggy":
            out.extend(cur[a])
            done.add(a)
            cur.pop(a, None)
            continue
        cur.setdefault(a, []).append(r)
        prev[a] = r.get("cell")
    for v in cur.values():
        out.extend(v)
    return out


def table(rows):
    agg = defaultdict(lambda: {"n": 0, "read": 0, "ok": 0})
    for r in rows:
        a = agg[(r.get("arm"), r.get("cell"))]
        a["n"] += 1
        a["read"] += r.get("reads_after_set", 0) > 0
        a["ok"] += bool(r.get("ans_ok"))
    return agg


def show(fn, dedupe=False):
    rows = load(fn)
    if dedupe:
        rows = first_run(rows)
    agg = table(rows)
    print(f"\n=== {fn}  (n={len(rows)}{', first run only' if dedupe else ''}) ===")
    print(f"{'arm':22s} " + " ".join(f"{c:>16s}" for c in CELLS))
    arms = sorted({k[0] for k in agg})
    for arm in arms:
        cells = []
        for c in CELLS:
            v = agg.get((arm, c))
            cells.append("       -/ -" if not v else
                         f"{v['read']:2d}/{v['n']:<2d} ok {v['ok']:2d}/{v['n']:<2d}")
        print(f"{arm:22s} " + " ".join(f"{x:>16s}" for x in cells))
    return agg


def fisher(fn, dedupe=False):
    from scipy.stats import fisher_exact
    rows = load(fn)
    if dedupe:
        rows = first_run(rows)
    agg = table(rows)
    pairs = [("nat_neg", "neg_buggy"), ("nat_neg", "sil_buggy"),
             ("nat_sil", "neg_buggy"), ("nat_sil", "sil_buggy")]

    def pool(prefix, cell):
        r = sum(v["read"] for (a, c), v in agg.items()
                if prefix in a and c == cell)
        n = sum(v["n"] for (a, c), v in agg.items()
                if prefix in a and c == cell)
        return r, n

    print(f"\n=== Fisher (read-after-set) for {fn} ===")
    for pref in ["nat_neg", "nat_sil"]:
        a, na = pool(pref, "neg_buggy")
        b, nb = pool(pref, "sil_buggy")
        if na and nb:
            _, p = fisher_exact([[a, na - a], [b, nb - b]])
            print(f"  {pref}: neg {a}/{na} vs sil {b}/{nb}   p={p:.2g}")


if __name__ == "__main__":
    args = sys.argv[1:]
    dedupe = "--dedupe" in args
    args = [a for a in args if a != "--dedupe"]
    if args and args[0] == "--fisher":
        for fn in args[1:]:
            show(fn, dedupe)
            fisher(fn, dedupe)
    else:
        for fn in args:
            show(fn, dedupe)