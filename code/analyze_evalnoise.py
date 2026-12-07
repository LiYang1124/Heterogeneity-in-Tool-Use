#!/usr/bin/env python3
"""Evaluation-sampling control.

The same saved adapters are evaluated twice, on two disjoint episode samples
(EVAL_SEED0 = 5000 and 9000).  If between-training-seed differences were mostly
evaluation noise, the same adapter re-evaluated on a fresh episode sample would
move by as much as different training seeds do.  This script compares:

  - |rate(adapter, sample A) - rate(adapter, sample B)|  (eval noise)
  - SD of per-seed rates within one arm on sample A       (seed spread)

Usage: python -I analyze_evalnoise.py MAIN.jsonl NOISE.jsonl [out.md]
"""
import json
import math
import sys

P = "/home/liyang/agent_idea/pilot/"
CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]
SHORT = {"pos_honest": "POS", "neg_buggy": "NEG", "sil_buggy": "SIL"}


def load(f):
    return [json.loads(l) for l in open(f if f.startswith("/") else P + f)]


def rates(rows):
    out = {}
    for r in rows:
        k = (r["arm"], r["cell"])
        a, b = out.get(k, (0, 0))
        out[k] = (a + (r["reads_after_set"] > 0), b + 1)
    return out


def main():
    main_rows = load(sys.argv[1])
    noise_rows = load(sys.argv[2])
    out_md = sys.argv[3] if len(sys.argv) > 3 else None
    A, B = rates(main_rows), rates(noise_rows)
    md = ["# Evaluation-sampling control (episode seeds 5000 vs 9000)", ""]
    md.append("Same adapters, disjoint evaluation episodes. `delta` is the "
              "change in read rate for the same adapter; `seed SD` is the "
              "between-seed spread of that arm on the main sample.\n")
    md.append("| arm | cell | sample A | sample B | delta | seed SD (main) |")
    md.append("|---|---|---|---|---|---|")
    arms = sorted({r["arm"] for r in noise_rows})
    deltas, sds = [], []
    for arm in arms:
        base = arm.rsplit("-s", 1)[0]
        for c in CELLS:
            if (arm, c) not in A or (arm, c) not in B:
                continue
            pa = A[(arm, c)][0] / A[(arm, c)][1]
            pb = B[(arm, c)][0] / B[(arm, c)][1]
            # per-seed SD on the main sample, same model+arm
            props = []
            for other in {r["arm"] for r in main_rows}:
                if not other.startswith(base + "-s"):
                    continue
                if (other, c) not in A:
                    continue
                props.append(A[(other, c)][0] / A[(other, c)][1])
            if not props:  # base row or label without a seed suffix
                continue
            mu = sum(props) / len(props)
            sd = (math.sqrt(sum((x - mu) ** 2 for x in props)
                            / (len(props) - 1)) if len(props) > 1 else float("nan"))
            d = abs(pa - pb)
            deltas.append(d)
            if not math.isnan(sd):
                sds.append(sd)
            md.append(f"| {arm} | {SHORT[c]} | {pa:.2f} | {pb:.2f} | "
                      f"{d:.2f} | {'n/a' if math.isnan(sd) else f'{sd:.2f}'} |")
    md.append("")
    if deltas:
        md.append(f"- mean |delta| across arms/cells: {sum(deltas)/len(deltas):.3f}")
    if sds:
        md.append(f"- mean between-seed SD: {sum(sds)/len(sds):.3f}")
    txt = "\n".join(md) + "\n"
    print(txt)
    if out_md:
        open(out_md, "w").write(txt)


if __name__ == "__main__":
    main()