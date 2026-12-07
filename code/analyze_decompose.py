#!/usr/bin/env python3
"""Summarize branch-prefix decomposition.

Each _decomp_*.txt ends with a JSON line from probe_decompose.py.  The
read-vs-answer log-odds is split exactly into a first-token margin and a
read-suffix/remaining-answer term; the SIL-POS gap of the log-odds is the sum
of the two gaps.
"""
import glob
import json

P = "/home/liyang/agent_idea/pilot/"
OUT = "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_DECOMP.md"


def main():
    rows = []
    for fn in sorted(glob.glob(P + "_decomp_*.txt")):
        for line in open(fn):
            line = line.strip()
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            if "rows" not in d:
                continue
            by = {}
            for r in d["rows"]:
                by.setdefault(r["cell"], []).append(r)
            if "pos_honest" not in by or "sil_buggy" not in by:
                continue
            def mean(cell, k):
                xs = [r[k] for r in by[cell]]
                return sum(xs) / len(xs)
            rows.append({
                "label": d["label"], "same": d.get("same_world", False),
                "pos": mean("pos_honest", "logodds"),
                "sil": mean("sil_buggy", "logodds"),
                "pos_first": mean("pos_honest", "first"),
                "sil_first": mean("sil_buggy", "first"),
                "pos_suf": mean("pos_honest", "suffix"),
                "sil_suf": mean("sil_buggy", "suffix"),
                "pos_p": mean("pos_honest", "p_read"),
                "sil_p": mean("sil_buggy", "p_read"),
            })
    out = ["# Branch-prefix decomposition", "",
           "The read-vs-answer log-odds is split exactly as",
           "`logodds = first + suffix`, where `first` is the first branch",
           "divergence and `suffix` is the read suffix against the remaining",
           "answer mass.  The SIL-POS gap of the log-odds is the sum of the",
           "two component gaps.", "",
           "| adapter | logodds POS | logodds SIL | gap | first gap | suffix gap | p_read POS | p_read SIL |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        gap = r["sil"] - r["pos"]
        fg = r["sil_first"] - r["pos_first"]
        sg = r["sil_suf"] - r["pos_suf"]
        out.append(f"| `{r['label']}` | {r['pos']:.2f} | {r['sil']:.2f} | "
                   f"{gap:+.2f} | {fg:+.2f} | {sg:+.2f} | "
                   f"{r['pos_p']:.3f} | {r['sil_p']:.3f} |")
    open(OUT, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()