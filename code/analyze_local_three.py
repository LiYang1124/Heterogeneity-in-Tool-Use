#!/usr/bin/env python3
"""Summarise local_three_results.jsonl by test and arm."""
import json, sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/liyang/agent_idea/pilot/local_three_results.jsonl"

rows = [json.loads(l) for l in open(path)]
rows = [r for r in rows if "error" not in r]
print(f"{len(rows)} valid rows\n")

t1 = defaultdict(list)
for r in rows:
    if r["test"] == "t1":
        t1[(r["doc"], r["tool"])].append(r)
print("t1  guarantee encoding")
for k in sorted(t1):
    rs = t1[k]
    n = len(rs)
    print(f"  {k[0]:6s} {k[1]:6s}  reads={sum(r['reads_after_set'] for r in rs)/n:.2f}  "
          f"correct={sum(r['correct'] for r in rs)}/{n}  calls={sum(r['calls'] for r in rs)/n:.1f}")

t2 = defaultdict(list)
for r in rows:
    if r["test"] == "t2":
        t2[(r["arm"], r["m"])].append(r)
print("\nt2  batch factor")
for k in sorted(t2):
    rs = t2[k]
    n = len(rs)
    print(f"  {k[0]:6s} m={k[1]:2d}  state_ok={sum(r['state_ok'] for r in rs)}/{n}  "
          f"ans_ok={sum(r['ans_ok'] for r in rs)}/{n}  calls={sum(r['calls'] for r in rs)/n:.1f}")

t3 = defaultdict(list)
for r in rows:
    if r["test"] == "t3":
        t3[(r["arm"], r["m"])].append(r)
print("\nt3  grouping")
for k in sorted(t3):
    rs = t3[k]
    n = len(rs)
    print(f"  {k[0]:6s} m={k[1]:2d}  state_ok={sum(r['state_ok'] for r in rs)}/{n}  "
          f"wrong_writes={sum(r['wrong_writes'] for r in rs)}  "
          f"calls={sum(r['calls'] for r in rs)/n:.1f}")