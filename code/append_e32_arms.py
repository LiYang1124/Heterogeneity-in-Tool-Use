#!/usr/bin/env python3
"""Append side-file rows to a main e32 results file, arm by arm.

Usage: append_e32_arms.py MAIN SIDE [SIDE ...]

An arm is appended only if it is absent from MAIN and complete in SIDE (all
three cells, equal episode counts).  Rerunning the script therefore cannot
duplicate rows, which matters because the results files are append-only and
the analysis does not deduplicate.
"""
import collections
import json
import sys


def by_arm(path):
    arms = collections.defaultdict(list)
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            arms[d["arm"]].append(d)
    return arms


def main():
    main_path, *side_paths = sys.argv[1:]
    have = by_arm(main_path)
    add = []
    for side in side_paths:
        for arm, rows in by_arm(side).items():
            if arm in have:
                print(f"skip {arm}: already in main ({len(have[arm])} rows)")
                continue
            cells = collections.Counter(r["cell"] for r in rows)
            if (set(cells) != {"pos_honest", "neg_buggy", "sil_buggy"}
                    or len(set(cells.values())) != 1):
                print(f"skip {arm}: incomplete cells {dict(cells)}")
                continue
            add += rows
            have[arm] = rows
            print(f"add  {arm}: {len(rows)} rows")
    with open(main_path, "a") as fh:
        for r in add:
            fh.write(json.dumps(r) + "\n")
    print(f"appended {len(add)} rows to {main_path}")


if __name__ == "__main__":
    main()