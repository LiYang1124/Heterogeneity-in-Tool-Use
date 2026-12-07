#!/usr/bin/env python3
"""Split-half validation of the post-hoc outcome classes (memory family).

The classes in analyze_e32.py are computed from the same 32 episodes whose
downstream accuracy they are used to summarize, so the class->accuracy table is
in-sample.  This script makes it out-of-sample without new training or new
evaluation: each cell's 32 episodes are cut into the first 16 evaluation seeds
(split A) and the last 16 (split B).  The class is assigned from split-A read
counts only, and the class->accuracy table is computed on split-B episodes
only.  Because EVAL_SEED0 + 37*ci + 13*s is the same across arms, the two
halves are the same episodes for every arm of a model.

A second, weaker check re-derives the class from split B and reports how often
the label changes; label stability bounds how much of a class effect can be an
artifact of which episodes happen to define the bin.

Usage: python -I analyze_split_half.py [out.md]
"""
import os
import sys

# -I drops the script directory from sys.path; add it explicitly so the shared
# analysis module is importable while still running isolated.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_e32 as A  # noqa: E402
from scipy.stats import mannwhitneyu

CELLS = A.CELLS
SHORT = A.SHORT
HALF = 16
CLASSES = ("cond-full", "cond-part", "intermediate", "suppress", "ineffective")


def halves(rows, arm, cell, n_half=HALF):
    rs = [r for r in rows if r["arm"] == arm and r["cell"] == cell]
    assert len(rs) == 2 * n_half, (arm, cell, len(rs))
    read = [r["reads_after_set"] > 0 for r in rs]
    ok = [bool(r.get("ans_ok")) for r in rs]
    return (read[:n_half], read[n_half:]), (ok[:n_half], ok[n_half:])


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_SPLIT_HALF.md")
    md = ["# Split-half validation of the post-hoc classes", "",
          "Class assigned from the first 16 evaluation seeds per cell (split A); "
          "downstream accuracy measured on the disjoint last 16 seeds (split B). "
          "No new training or evaluation. Episodes are identical across arms "
          "within a model, so the split is paired.",
          "",
          "| model | run | class A | class B | agree | split-B acc POS/NEG/SIL |",
          "|---|---|---|---|---|---|"]
    runs = []          # (model, kind, seed, clsA, clsB, accB)
    for model in A.MODELS:
        rows = A.model_rows(model)
        if not rows:
            continue
        for arm in sorted({r["arm"] for r in rows}):
            kind, seed = A.arm_seed(arm)
            if kind not in ("nat_sil", "nat_neg"):
                continue
            read, ok = {}, {}
            for c in CELLS:
                read[c], ok[c] = halves(rows, arm, c)
            rA = {c: sum(read[c][0]) for c in CELLS}
            rB = {c: sum(read[c][1]) for c in CELLS}
            rF = {c: rA[c] + rB[c] for c in CELLS}
            clsA = A.classify(rA["pos_honest"], rA["neg_buggy"],
                              rA["sil_buggy"], HALF)
            clsB = A.classify(rB["pos_honest"], rB["neg_buggy"],
                              rB["sil_buggy"], HALF)
            clsF = A.classify(rF["pos_honest"], rF["neg_buggy"],
                              rF["sil_buggy"], 2 * HALF)
            accB = {c: sum(ok[c][1]) for c in CELLS}
            runs.append((model, kind, seed, clsA, clsB, clsF, accB))
            md.append(f"| {model} | {kind}-s{seed} | {clsA} | {clsB} | "
                      f"{'yes' if clsA == clsB else 'NO'} | "
                      + "/".join(str(accB[c]) for c in CELLS) + "/16 |")
    md.append("")

    md.append("## Label stability under the split\n")
    same = sum(r[3] == r[4] for r in runs)
    sameF = sum(r[4] == r[5] for r in runs)
    md.append(f"- split A vs split B: {same}/{len(runs)} runs keep the same "
              f"label; split B vs full 32: {sameF}/{len(runs)}.")
    trans = {}
    for model, kind, seed, clsA, clsB, clsF, _ in runs:
        if clsA != clsB:
            trans[(clsA, clsB)] = trans.get((clsA, clsB), 0) + 1
    if trans:
        md.append("- transitions (A->B): " + ", ".join(
            f"{a}->{b} x{v}" for (a, b), v in sorted(trans.items())) + ".")
    md.append("")

    md.append("## Held-out accuracy by split-A class\n")
    md.append("Accuracy on split-B episodes (16 per cell), pooled over runs. "
              "Compare with the in-sample Table 2 of the paper; if the class "
              "carries no information beyond the episodes that defined it, the "
              "held-out columns will not separate.\n")
    md.append("| class (from A) | runs | POS acc | NEG acc | SIL acc |")
    md.append("|---|---|---|---|---|")
    agg = {}
    for model, kind, seed, clsA, clsB, clsF, accB in runs:
        a = agg.setdefault(clsA, {"runs": 0, "acc": dict.fromkeys(CELLS, 0)})
        a["runs"] += 1
        for c in CELLS:
            a["acc"][c] += accB[c]
    tot = {"runs": len(runs)}
    for cls in CLASSES:
        if cls not in agg:
            continue
        a = agg[cls]
        md.append(f"| {cls} | {a['runs']} | " + " | ".join(
            f"{a['acc'][c]}/{a['runs'] * HALF}" for c in CELLS) + " |")
    md.append("")

    # Run-level contrast: does the held-out SIL accuracy separate the runs whose
    # split-A label says the rule is conditional from those labelled suppressed?
    cond = [r[6]["sil_buggy"] / HALF for r in runs
            if r[3] in ("cond-full", "cond-part")]
    supp = [r[6]["sil_buggy"] / HALF for r in runs if r[3] == "suppress"]
    md.append("## Run-level contrast on held-out SIL accuracy\n")
    if cond and supp:
        try:
            p = mannwhitneyu(cond, supp, alternative="two-sided").pvalue
        except ValueError:
            p = float("nan")
        md.append(f"- conditional runs (split-A label cond-full or cond-part, "
                  f"n={len(cond)}): mean held-out SIL accuracy "
                  f"{sum(cond)/len(cond):.2f}; suppressed runs (n={len(supp)}): "
                  f"{sum(supp)/len(supp):.2f}; two-sided Mann-Whitney "
                  f"p={p:.4g}.")
        md.append("- Runs, not episodes, are the units here: a run's 16 "
                  "held-out episodes share one adapter and are not independent, "
                  "so the episode-level Table 2 counts would overstate the "
                  "evidence. This test is reported as a description of how far "
                  "the classes separate out of sample, not as a confirmatory "
                  "inference.\n")
    else:
        md.append("- one of the two groups is empty; no contrast computed.\n")

    md.append("## Caveats\n")
    md.append("- Both halves come from the same adapters and the same doc "
              "conditions; the split tests generalization to new evaluation "
              "episodes, not to new models, seeds, or task variants.")
    md.append("- The class rule is still post hoc; the split makes its "
              "accuracy summary out-of-sample but does not preregister it.")
    md.append("- Split B reuses the upper half of the evaluation-seed range, "
              "which is not a random sample of task instances; the seed "
              "formula makes the halves disjoint but not exchangeable in any "
              "guaranteed sense.")
    open(out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()