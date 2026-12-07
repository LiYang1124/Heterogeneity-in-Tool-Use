#!/usr/bin/env python3
"""Held-out-world and decision-token loss table.

Reads _heldout_gpu*.jsonl (eval_loss_fs2.py) and idea-stage/frac_losses.json
(demo-averaged floors).  The held-out full loss uses fresh worlds (PROBE_SEED
12345) but the same label process; the decision loss is the CE at the first
token of the read/no-read branch, against the Bayes-optimal -log p(branch).
"""
import glob
import json
import os

P = "/home/liyang/agent_idea/pilot/"
OUT = "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_HELDOUT.md"
FLOORS = "/home/liyang/agent_idea/idea-stage/frac_losses.json"


def main():
    rows = {}
    for fn in glob.glob(P + "_heldout_gpu*.jsonl"):
        for line in open(fn):
            line = line.strip()
            if line:
                d = json.loads(line)
                rows[d["label"]] = d
    floors = {}
    if os.path.exists(FLOORS):
        for r in json.load(open(FLOORS)):
            floors[(r["arm"], r["seed"])] = r["floor_demo"]
    out = ["# Held-out worlds and decision-token loss", "",
           "Fresh worlds (`PROBE_SEED=12345`), same label process.  `full` is",
           "the mean over demonstrations of each demo's mean token CE; `floor`",
           "is the demo-averaged population entropy from `frac_losses.json`.",
           "`decision` is the CE at the first token of the read/no-read branch;",
           "`dfloor` is the optimal -log p(branch).  The last column is the",
           "excess decision loss over that optimum.", "",
           "| adapter | full | floor | full/floor | decision | dfloor | excess |",
           "|---|---|---|---|---|---|---|"]
    for label in sorted(rows):
        d = rows[label]
        arm, seed = label.rsplit("-s", 1)
        seed = int(seed.split("c")[0]) if seed[0].isdigit() else None
        # labels are fs3b-nat_sil-s0 / fs3bR-nat_frac250-s0
        model, rest = label.split("-", 1)
        arm = rest.rsplit("-s", 1)[0]
        fl = floors.get((arm, seed))
        ratio = (d["full_loss"] / fl) if fl else float("nan")
        out.append(f"| `{label}` | {d['full_loss']:.4f} | "
                   f"{fl:.4f} | {ratio:.2f} | {d['decision_loss']:.4f} | "
                   f"{d['decision_floor']:.4f} | {d['decision_excess']:+.4f} |")
    open(OUT, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()