#!/usr/bin/env python3
"""Hysteresis test for the multi-record memory bank.

If top-k majority consolidation creates a threshold nonlinearity, the same
(kappa, delta) should admit two stable stale fractions depending on whether the
bank starts fresh or stale. That would be a genuine bistability, not a
corollary of the two-state chain (which is monostable).

Usage: coupling_hysteresis.py
"""
import json, random, statistics
from collections import defaultdict

KAPPAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
DELTAS = [0.05, 0.1, 0.2]
ALPHA = 1.0
SEEDS = 20
T = 30000
BURN = 10000


def run(delta, kappa, seed, init_stale, n_facts=20, budget=6, topk=3):
    rng = random.Random(seed)
    bank = defaultdict(list)
    true_val = {}
    clock = 0
    for f in range(n_facts):
        # fresh start: true value 0, record 0 (fresh)
        # stale start: true value 1, record 0 (stale)
        true_val[f] = 1 if init_stale else 0
        bank[f].append((clock, 0, not init_stale))
        clock += 1

    n_stale = n = 0
    for t in range(T):
        f = rng.randrange(n_facts)
        clock += 1
        if rng.random() < delta:
            true_val[f] += 1
        recs = sorted(bank[f], key=lambda r: -r[0])[:topk]
        if not recs:
            recs = [(clock, true_val[f], True)]
        if rng.random() < kappa:
            vals = [r[1] for r in recs]
            vals.sort(key=lambda v: (-vals.count(v), v))
            val = vals[0]
        else:
            val = true_val[f]
        bank[f].append((clock, val, val == true_val[f]))
        bank[f].sort(key=lambda r: -r[0])
        del bank[f][budget:]
        if t >= BURN:
            n += 1
            n_stale += (bank[f][0][1] != true_val[f])
    return n_stale / n if n else 0.0


def main():
    rows = []
    for delta in DELTAS:
        for kappa in KAPPAS:
            fresh = [run(delta, kappa, s, False) for s in range(SEEDS)]
            stale = [run(delta, kappa, s, True) for s in range(SEEDS)]
            mf, ms = statistics.mean(fresh), statistics.mean(stale)
            gap = ms - mf
            rows.append({"delta": delta, "kappa": kappa, "fresh": mf,
                         "stale": ms, "gap": gap,
                         "sd_f": statistics.pstdev(fresh),
                         "sd_s": statistics.pstdev(stale)})
            print(f"d={delta:.2f} k={kappa:.1f} fresh={mf:.3f} stale={ms:.3f} "
                  f"gap={gap:+.3f}", flush=True)
    with open("/home/liyang/agent_idea/pilot/coupling_hysteresis.json", "w") as f:
        json.dump(rows, f, indent=1)
    worst = max(rows, key=lambda r: abs(r["gap"]))
    print(f"MAX |gap|: {worst['gap']:+.3f} at d={worst['delta']} k={worst['kappa']}")


if __name__ == "__main__":
    main()