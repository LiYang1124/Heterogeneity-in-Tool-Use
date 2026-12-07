#!/usr/bin/env python3
"""Merge the corrected filesystem shuffled-control runs into the main results.

The 2026-11-18 `nat_rand` rows were trained with a demonstration generator that
applied the hard-link write-through before the read decision; they are dropped
here and replaced by the `_randfix` reruns, whose labels carry an `R` suffix
(fs3bR/fs4bR) so they never overwrote the originals.  The R suffix is removed in
the merged file, so `analyze_fs.py` groups the corrected runs with their model.

Usage: python -I merge_randfix.py [out.jsonl]
"""
import json
import os
import sys

P = "/home/liyang/agent_idea/pilot/"
OLD = P + "sft_mcpfs_results_fs_e32.jsonl"
NEW = P + "sft_mcpfs_results_randfix_e32.jsonl"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else (
        P + "sft_mcpfs_results_fs_e32_randfix.jsonl")
    old = [json.loads(l) for l in open(OLD)]
    # Drop old shuffled-control rows only; main arms and POS-only controls are
    # unaffected by the generator bug.
    kept = [r for r in old if "-nat_rand-" not in r["arm"]]
    dropped = len(old) - len(kept)
    new = []
    if os.path.exists(NEW):
        for line in open(NEW):
            r = json.loads(line)
            # The first wave of reruns passed TD_TAG with a trailing dash, so
            # its rows read fs4bR--nat_rand-s*.  Normalise both forms.
            arm = r["arm"].replace("fs3bR--", "fs3b-").replace(
                "fs4bR--", "fs4b-")
            arm = arm.replace("fs3bR-", "fs3b-").replace("fs4bR-", "fs4b-")
            r["arm"] = arm
            new.append(r)
    with open(out, "w") as f:
        for r in kept + new:
            f.write(json.dumps(r) + "\n")
    want = [f"fs{m}-nat_rand-s{s}" for m in ("3b", "4b") for s in range(3)]
    counts = {w: sum(1 for r in new if r["arm"] == w) for w in want}
    print(f"kept {len(kept)} old rows (dropped {dropped} confounded "
          f"nat_rand), added {len(new)} corrected rows -> {out}")
    print("corrected rows per label: " +
          ", ".join(f"{w} {counts[w]}" for w in want))
    missing = [w for w in want if counts[w] != 96]
    if missing:
        print("WARNING: incomplete labels: " + ", ".join(missing))


if __name__ == "__main__":
    main()