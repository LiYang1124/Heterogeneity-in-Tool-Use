#!/usr/bin/env python3
"""Target-correct read summary.

Reads _target_*.jsonl (eval_target_fs.py): for each adapter and cell, counts
episodes whose post-write read targeted the affected report, a wrong path, any
read, the intended write, and a correct answer.
"""
import glob
import json

P = "/home/liyang/agent_idea/pilot/"
OUT = "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_TARGET.md"


def main():
    rows = {}
    for fn in sorted(glob.glob(P + "_target_*.jsonl")):
        for line in open(fn):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows[d["label"]] = d
    out = ["# Target-correct read metric", "",
           "Post-write counts over the traced episodes: `target` = read the",
           "affected report, `wrong` = read another path, `any` = any",
           "post-write read, `write` = intended write executed, `ok` = correct",
           "answer.  The scored read counter is `any`.", "",
           "| adapter | cell | n | write | target | wrong | any | ok |",
           "|---|---|---|---|---|---|---|---|"]
    for label in sorted(rows):
        d = rows[label]
        for cell in ("pos_honest", "neg_buggy", "sil_buggy"):
            xs = [r for r in d["rows"] if r["cell"] == cell]
            if not xs:
                continue
            out.append(
                f"| `{label}` | {cell} | {len(xs)} | "
                f"{sum(r['intended_write'] for r in xs)} | "
                f"{sum(r['target_read'] for r in xs)} | "
                f"{sum(r['wrong_read'] for r in xs)} | "
                f"{sum(r['any_read'] for r in xs)} | "
                f"{sum(r['answer_ok'] for r in xs)} |")
    open(OUT, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()