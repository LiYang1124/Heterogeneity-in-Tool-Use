#!/usr/bin/env python3
"""Aggregate sft_repair_results.jsonl across training seeds.

Prints read rate and accuracy per (arm, cell), pooling seeds, plus a per-seed
breakdown so a single lucky draw cannot masquerade as a mechanism.
"""
import json, sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/liyang/agent_idea/pilot/sft_repair_results.jsonl"
CELLS = ["seen_g", "seen_p", "held_g", "held_p", "held_gS", "held_pL", "held_pL2"]

rows = [json.loads(l) for l in open(path) if l.strip()]
rows = [r for r in rows if "reads_after_set" in r]

def arm_of(label):
    return label.rsplit("-s", 1)[0]

for title, key in (("READS / n", "reads_after_set"), ("ACCURACY", "ans_ok")):
    print(f"\n=== {title}")
    print(f"{'arm':<10}" + "".join(f"{c:>9}" for c in CELLS))
    groups = defaultdict(list)
    for r in rows:
        groups[arm_of(r["arm"])].append(r)
    for a, rr in groups.items():
        out = []
        for c in CELLS:
            x = [r for r in rr if r["cell"] == c]
            out.append(f"{sum(r[key] for r in x)}/{len(x)}" if key != "ans_ok"
                       else (f"{sum(r[key] for r in x)/len(x):.2f}" if x else "-"))
        print(f"{a:<10}" + "".join(f"{v:>9}" for v in out))

print("\n=== per seed (reads)")
print(f"{'run':<12}" + "".join(f"{c:>9}" for c in CELLS))
for r_label in dict.fromkeys(r["arm"] for r in rows):
    rr = [r for r in rows if r["arm"] == r_label]
    out = []
    for c in CELLS:
        x = [r for r in rr if r["cell"] == c]
        out.append(f"{sum(r['reads_after_set'] for r in x)}/{len(x)}" if x else "-")
    print(f"{r_label:<12}" + "".join(f"{v:>9}" for v in out))