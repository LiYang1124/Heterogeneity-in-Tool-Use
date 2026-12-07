#!/usr/bin/env python3
"""Summarize validity_pilot_results.jsonl."""
import json, collections, sys

path = sys.argv[1] if len(sys.argv) > 1 else "pilot/validity_pilot_results.jsonl"
rows = [json.loads(l) for l in open(path)]
g = collections.defaultdict(list)
for r in rows:
    g[(r["set"], r["variant"], r["cond"])].append(r)

print(f"{'set':6} {'variant':13} {'cond':9} {'n':>3} {'correct':>8} {'stale':>7} {'other':>7}")
for k in sorted(g):
    rs = g[k]
    n = len(rs)
    c = sum(r["correct"] for r in rs) / n
    s = sum(r["hit_comp"] and not r["hit_target"] for r in rs) / n
    o = 1 - c - s
    print(f"{k[0]:6} {k[1]:13} {k[2]:9} {n:3d} {c:8.2f} {s:7.2f} {o:7.2f}")

print("\nKey contrasts")
def acc(s, v, c):
    rs = g[(s, v, c)]
    return sum(r["correct"] for r in rs) / len(rs) if rs else float("nan")

for s in ("real", "synth"):
    vs = ("latest_real", "latest_false") if s == "real" else ("latest_real", "latest_false")
    print(f"\n[{s}]")
    for v in vs:
        print(f"  {v:13} only {acc(s,v,'only'):.2f}  chrono {acc(s,v,'chrono'):.2f}  reversed {acc(s,v,'reversed'):.2f}")

print("\nPaper-style A(only)-vs-B(chrono), latest_real:",
      f"{acc('real','latest_real','only'):.3f} -> {acc('real','latest_real','chrono'):.3f}")