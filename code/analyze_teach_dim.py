#!/usr/bin/env python3
"""Pivot sft_teach_dim_results.jsonl into the arm x cell read-rate table.

Also classifies each arm to the nearest concept corner:
    A = (1,1,1,1)  always re-read
    N = (0,0,0,0)  never re-read
    C = (0,1,0,1)  read iff unguaranteed
"""
import json, sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/liyang/agent_idea/pilot/sft_teach_dim_results.jsonl"
CELLS = ["seen_g", "seen_p", "held_g", "held_p", "held_gS", "held_pL"]
CORNERS = {"A": tuple([1]*6), "N": tuple([0]*6), "C": (0, 1, 0, 1, 0, 1)}

rows = [json.loads(l) for l in open(path) if l.strip()]
rows = [r for r in rows if "reads_after_set" in r]

agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    agg[r["arm"]][r["cell"]].append(r["reads_after_set"])

arms = list(agg)
print(f"{'arm':<8}" + "".join(f"{c:>9}" for c in CELLS) + "   n   ans_ok   nearest")
for a in arms:
    v = [sum(agg[a][c]) / max(len(agg[a][c]), 1) for c in CELLS]
    n = sum(len(agg[a][c]) for c in CELLS)
    ok = [r["ans_ok"] for r in rows if r["arm"] == a]
    okr = sum(ok) / max(len(ok), 1)
    best = min(CORNERS, key=lambda k: sum((x - y) ** 2 for x, y in zip(v, CORNERS[k])))
    print(f"{a:<8}" + "".join(f"{x:9.2f}" for x in v) +
          f" {n:4d}   {okr:5.2f}   {best}")

print("\nC = read iff unguaranteed; A = always; N = never")
print("target concept is C, and it needs >=1 positive AND >=1 negative demo")