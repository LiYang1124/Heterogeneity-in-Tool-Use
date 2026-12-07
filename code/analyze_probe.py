#!/usr/bin/env python3
"""Summarize the read-branch probability probes.

Each _probe_*.txt file ends with one JSON line produced by probe_read_prob.py.
Reports per-cell means and the POS->SIL gap (the conditional propensity),
with a Welch t-test and a Mann-Whitney test over episodes.  The greedy read
metric is call-level; this probe asks whether the model assigns more mass to
the read branch on the silent cell even when greedy decoding does not emit it.
"""
import glob
import json
import math
import os
import sys

from scipy.stats import mannwhitneyu, ttest_ind

P = "/home/liyang/agent_idea/pilot/"
OUT = "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_PROBE.md"


def load(fn):
    with open(fn) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("{"):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "rows" in d:
                    return d
    return None


def main():
    files = sorted(glob.glob(P + "_probe_*.txt"))
    rows = []
    for fn in files:
        d = load(fn)
        if not d:
            continue
        by = {}
        for r in d["rows"]:
            by.setdefault(r["cell"], []).append(r["p_read"])
        if "pos_honest" not in by or "sil_buggy" not in by:
            continue
        a, b = by["pos_honest"], by["sil_buggy"]
        t = ttest_ind(b, a, equal_var=False)
        u = mannwhitneyu(b, a, alternative="two-sided")
        rows.append({
            "label": d["label"], "arm": d["arm"], "n": len(a),
            "pos": sum(a) / len(a), "sil": sum(b) / len(b),
            "gap": sum(b) / len(b) - sum(a) / len(a),
            "t_p": t.pvalue, "mw_p": u.pvalue,
        })
    lines = ["# Canonical-continuation read-score probe", "",
             "Canonical continuations after the write result: the read call, "
             "`yes`, `no`; `p_read` is the softmax over their sequence "
             "log-probabilities.  The greedy read metric counts an emitted "
             "tool call, so a multi-token read branch can lose to a one-token "
             "`yes` even when it carries substantial probability mass.  "
             "`gap = SIL - POS` is the canonical-continuation read-score gap, a restricted",
             "score rather than an execution probability.  The p-values treat 32",
             "episodes per cell as independent and are descriptive; each arm",
             "has three training seeds.", "",
             "| adapter | n/cell | p_read POS | p_read SIL | gap | Welch t p | Mann-Whitney p |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['n']} | {r['pos']:.3f} | {r['sil']:.3f} | "
            f"{r['gap']:+.3f} | {r['t_p']:.2g} | {r['mw_p']:.2g} |")
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()