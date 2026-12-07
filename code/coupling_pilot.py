#!/usr/bin/env python3
"""Pilot for the self-generated-memory staleness law.

Claim: if a memory update consolidates a retrieved record (same content, fresh
timestamp) with probability kappa, and the fact drifts with probability delta,
the stationary stale fraction of the top record is

    pi_S = delta / (delta + 1 - kappa),

independent of the update rate alpha.

Two modes:
  exact : the top record is replaced each update (the two-state chain; sanity check)
  bank  : multi-record bank, top-k consolidation by majority, recency eviction

Usage: coupling_pilot.py [exact|bank]
"""
import json, random, statistics, sys
from collections import defaultdict

KAPPAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
DELTAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3]
ALPHAS = [1.0, 0.5, 0.1]
SEEDS = 20
T = 40000
BURN = 10000


def pred(delta, kappa):
    if delta == 0.0:
        return 0.0          # fresh start; no drift means no staleness even at kappa=1
    return delta / (delta + 1.0 - kappa)


def run_exact(delta, kappa, alpha, seed):
    rng = random.Random(seed)
    stale = False          # top record is stale
    n_stale = n = 0
    for t in range(T):
        if rng.random() < alpha:
            # update: consolidate (stay stale) with prob kappa, else fresh obs
            if stale:
                stale = rng.random() < kappa
            else:
                # fresh record; fact may have drifted since
                stale = rng.random() < delta
            if t >= BURN:
                n += 1
                n_stale += stale
    return n_stale / n if n else 0.0


def run_bank(delta, kappa, alpha, seed, n_facts=20, budget=6, topk=3):
    """Multi-record bank. Consolidation writes the majority value of the top-k
    retrieved records with a fresh timestamp; a fresh observation writes the true
    value. Retrieval is by recency. Drift is applied per fact per update."""
    rng = random.Random(seed)
    # each fact: list of (timestamp, value, is_true_at_write)
    bank = defaultdict(list)
    true_val = {}
    clock = 0
    for f in range(n_facts):
        true_val[f] = 0
        bank[f].append((clock, 0, True))
        clock += 1

    n_stale = n = 0
    for t in range(T):
        f = rng.randrange(n_facts)
        if rng.random() >= alpha:
            continue
        clock += 1
        # drift
        if rng.random() < delta:
            true_val[f] += 1
        recs = sorted(bank[f], key=lambda r: -r[0])[:topk]
        if not recs:
            recs = [(clock, true_val[f], True)]
        if rng.random() < kappa:
            # consolidate: majority value among top-k, fresh timestamp
            vals = [r[1] for r in recs]
            vals.sort(key=lambda v: (-vals.count(v), v))
            val = vals[0]
        else:
            val = true_val[f]
        bank[f].append((clock, val, val == true_val[f]))
        # evict oldest beyond budget
        bank[f].sort(key=lambda r: -r[0])
        del bank[f][budget:]
        if t >= BURN:
            n += 1
            top = bank[f][0]
            n_stale += (top[1] != true_val[f])
    return n_stale / n if n else 0.0


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "exact"
    fn = run_exact if mode == "exact" else run_bank
    rows = []
    for delta in DELTAS:
        for kappa in KAPPAS:
            p = pred(delta, kappa)
            for alpha in ALPHAS:
                vals = [fn(delta, kappa, alpha, s) for s in range(SEEDS)]
                m = statistics.mean(vals)
                sd = statistics.pstdev(vals)
                rows.append({"mode": mode, "delta": delta, "kappa": kappa,
                             "alpha": alpha, "pi_S": m, "sd": sd, "pred": p})
                print(f"{mode} d={delta:.2f} k={kappa:.1f} a={alpha:.1f} "
                      f"pi_S={m:.3f} (pred {p:.3f}) sd={sd:.3f}", flush=True)
    with open(f"/home/liyang/agent_idea/pilot/coupling_pilot_{mode}.json", "w") as f:
        json.dump(rows, f, indent=1)
    # alpha-independence: max spread across alpha per (delta,kappa)
    worst = 0.0
    for delta in DELTAS:
        for kappa in KAPPAS:
            vs = [r["pi_S"] for r in rows
                  if r["delta"] == delta and r["kappa"] == kappa]
            worst = max(worst, max(vs) - min(vs))
    print(f"MAX alpha-spread: {worst:.4f}")


if __name__ == "__main__":
    main()