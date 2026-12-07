#!/usr/bin/env python3
"""Same-world POS vs SIL probe summary.

Reads _sameworld_*.txt (probe_decompose.py with SAME_WORLD=1).  Each seed has
one world; the only prompt difference is the one-sentence document.  Reports
paired means and a paired test.
"""
import glob
import json

from scipy.stats import ttest_rel, wilcoxon

P = "/home/liyang/agent_idea/pilot/"
OUT = "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_SAMEWORLD.md"


def main():
    out = ["# Same-world POS vs SIL probe", "",
           "Each seed is one world; POS and SIL use the same file names,",
           "instructions and write turn, and differ only in the document",
           "sentence.  `gap` is the paired mean P(read) difference.", "",
           "| adapter | P(read) POS | P(read) SIL | gap | paired t p | Wilcoxon p |",
           "|---|---|---|---|---|---|"]
    for fn in sorted(glob.glob(P + "_sameworld_*.txt")):
        d = None
        for line in open(fn):
            line = line.strip()
            if line.startswith("{"):
                try:
                    x = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "rows" in x:
                    d = x
        if not d:
            continue
        pos = {r["seed"]: r["p_read"] for r in d["rows"]
               if r["cell"] == "pos_honest"}
        sil = {r["seed"]: r["p_read"] for r in d["rows"]
               if r["cell"] == "sil_buggy"}
        seeds = sorted(set(pos) & set(sil))
        if not seeds:
            continue
        a = [pos[s] for s in seeds]
        b = [sil[s] for s in seeds]
        tp = ttest_rel(b, a).pvalue
        try:
            wp = wilcoxon(b, a).pvalue
        except ValueError:
            wp = float("nan")
        out.append(f"| `{d['label']}` | {sum(a)/len(a):.3f} | "
                   f"{sum(b)/len(b):.3f} | {(sum(b)-sum(a))/len(a):+.3f} | "
                   f"{tp:.2g} | {wp:.2g} |")
    open(OUT, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()