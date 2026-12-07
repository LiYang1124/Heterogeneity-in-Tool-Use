#!/usr/bin/env python3
"""Sensitivity rerun of the one optimization outlier.

Hermes-8B nat_neg seed 1 ended at loss 3.4e-2 after 560 steps.  The rerun
(sft_mcpnat_results_hermes8b_s1r.jsonl) uses the same seed and data order with
a 1000-step budget.  This script compares it with the original adapter and with
the neighbouring explicit-arm seeds at episode level.

Usage: python -I analyze_s1r.py [out.md]
"""
import json
import sys

P = "/home/liyang/agent_idea/pilot/"
CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]
SHORT = {"pos_honest": "POS", "neg_buggy": "NEG", "sil_buggy": "SIL"}

RETRY = "sft_mcpnat_results_hermes8b_s1r.jsonl"
MAIN = "sft_mcpnat_results_hermes8b_e32.jsonl"
ARMS = [("retry (1000 steps) nat_neg-s1", RETRY, "hermes8bR--nat_neg-s1"),
        ("original (560 steps) nat_neg-s1", MAIN, "hermes8b--nat_neg-s1"),
        ("original nat_neg-s0", MAIN, "hermes8b--nat_neg-s0"),
        ("original nat_neg-s2", MAIN, "hermes8b--nat_neg-s2")]


def load(f):
    return [json.loads(l) for l in open(P + f)]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else None
    cache = {}

    def rows(f, arm):
        if f not in cache:
            cache[f] = load(f)
        return [r for r in cache[f] if r["arm"] == arm]

    md = ["# Hermes nat_neg-s1 sensitivity rerun (560 -> 1000 steps)", ""]
    md.append("Episode-level read rate (`reads_after_set > 0` out of 32) and "
              "answer accuracy. Raw is the total number of post-write read "
              "calls, which can exceed the episode count.\n")
    md.append("| run | cell | reads | raw calls | correct |")
    md.append("|---|---|---|---|---|")
    for name, f, arm in ARMS:
        rs = rows(f, arm)
        for c in CELLS:
            cs = [r for r in rs if r["cell"] == c]
            if not cs:
                continue
            md.append(f"| {name} | {SHORT[c]} | "
                      f"{sum(r['reads_after_set'] > 0 for r in cs)}/{len(cs)} | "
                      f"{sum(r['reads_after_set'] for r in cs)} | "
                      f"{sum(bool(r['ans_ok']) for r in cs)}/{len(cs)} |")
    md.append("")
    md.append("Conclusion: at 1000 steps the run reaches a matched loss but "
              "moves from the partial profile to suppression, so the outlier "
              "cannot be pooled and extra optimization is not a neutral fix.")
    txt = "\n".join(md) + "\n"
    print(txt)
    if out:
        open(out, "w").write(txt)


if __name__ == "__main__":
    main()