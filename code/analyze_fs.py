#!/usr/bin/env python3
"""Analysis for the filesystem task family (second MCP server).

Reads sft_mcpfs_results*.jsonl, prints per-model, per-seed read rates and the
post-hoc outcome classes (same rule as analyze_e32.py), then paired NEG-vs-SIL
tests within each arm and pooled Fisher tests against the base model.

Usage: python -I analyze_fs.py [results.jsonl] [out.md]
"""
import json
import math
import os
import re
import sys

from scipy.stats import fisher_exact

P = "/home/liyang/agent_idea/pilot/"
CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]
SHORT = {"pos_honest": "POS", "neg_buggy": "NEG", "sil_buggy": "SIL"}
CUT = (0.375, 0.5, 0.875, 0.75)


def load(path):
    return [json.loads(l) for l in open(path)]


def split_label(label):
    """'fs4b-nat_sil-s2' -> ('fs4b', 'nat_sil', 2); base has seed None."""
    model, rest = label.split("-", 1)
    if rest == "nat_base":
        return model, "base", None
    arm, seed = rest.rsplit("-s", 1)
    try:
        return model, arm, int(seed)
    except ValueError:
        return model, rest, None


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar(n10, n01):
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)


def classify(pos, neg, sil, n, cut=CUT):
    lo, mid, hi, top = cut
    p, g, s = pos / n, neg / n, sil / n
    leak = g <= mid or s <= mid
    if p <= lo and leak:
        return "suppress"
    if p <= lo and not leak:
        return "cond-full" if (pos == 0 and g >= hi and s >= hi) else "cond-part"
    if p >= top:
        return "ineffective"
    return "intermediate"


def ok(r):
    """Re-score the yes/no answer from the raw text, so rows written before a
    parser tweak are scored the same way as rows written after it."""
    ms = re.findall(r"\b(yes|no)\b", str(r.get("answer") or "").lower())
    return bool(ms) and ((ms[-1] == "yes") == bool(r["truth"]))


def reads(g, cell):
    return [r["reads_after_set"] > 0 for r in g.get(cell, [])]


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else (
        P + "sft_mcpfs_results_fs_e32_randfix.jsonl")
    out = sys.argv[2] if len(sys.argv) > 2 else (
        "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_FS_TABLES.md")
    rows = load(inp)
    G = {}
    for r in rows:
        key = split_label(r["arm"])
        G.setdefault(key, {}).setdefault(r["cell"], []).append(r)
    models = sorted({k[0] for k in G})
    lines = ["# Filesystem task family (second MCP server)", "",
             f"Source: `{os.path.basename(inp)}`; {len(rows)} episode rows.",
             "Read = at least one `read_text_file` call after `write_file`.",
             "`ans_ok` is re-scored from the raw yes/no answer.",
             "The class column uses the memory-family rule and is printed for",
             "continuity with those tables; the paper reports cell-level rates",
             "only (Section 3.4), because the rule labels a doc-conditional",
             "filesystem run `suppress`.", ""]
    if "_randfix" in os.path.basename(inp):
        lines += ["Control provenance: the `nat_rand` rows are the 2026-11-19",
                  "rerun built with the corrected demonstration generator",
                  "(`traj` applies the hard-link write-through only when the demo",
                  "reads). The 2026-11-18 rows, whose 55 no-read silent demos",
                  "answered a state they never exposed, are not in this file; see",
                  "merge_randfix.py. Shuffled runs still end at a higher terminal",
                  "loss than the main arms, so the optimization confound applies",
                  "here too.", ""]
    else:
        lines += ["WARNING: this file is not the merged `_randfix` file, so its",
                  "`nat_rand` rows are the 2026-11-18 runs whose generator applied",
                  "the hard-link write-through before the read decision. Use",
                  "`python -I merge_randfix.py` and analyse the merged file.", ""]

    for model in models:
        lines += [f"## {model}", "",
                  "| arm | seed | POS | NEG | SIL | class | acc POS/NEG/SIL |",
                  "|---|---|---|---|---|---|---|"]
        for (m, a, s), g in sorted(
                [(k, v) for k, v in G.items() if k[0] == model],
                key=lambda kv: (str(kv[0][1]), kv[0][2] if kv[0][2] is not None else -1)):
            n = {c: len(reads(g, c)) for c in CELLS}
            if len(set(n.values())) != 1 or not n["pos_honest"]:
                continue
            rd = {c: sum(reads(g, c)) for c in CELLS}
            cls = classify(rd["pos_honest"], rd["neg_buggy"], rd["sil_buggy"],
                           n["pos_honest"])
            acc = [sum(ok(r) for r in g.get(c, [])) for c in CELLS]
            lines.append(f"| {a} | {s if s is not None else '-'} | "
                         f"{rd['pos_honest']}/{n['pos_honest']} | "
                         f"{rd['neg_buggy']}/{n['neg_buggy']} | "
                         f"{rd['sil_buggy']}/{n['sil_buggy']} | {cls} | "
                         f"{acc[0]}/{acc[1]}/{acc[2]} |")

        lines += ["", "Pooled over seeds:", "",
                  "| arm | POS | NEG | SIL | classes |", "|---|---|---|---|---|"]
        pooled = {}
        for arm in ("base", "nat_sil", "nat_neg", "nat_pos", "nat_rand"):
            gs = [v for (m, a, s), v in G.items() if m == model and a == arm]
            if not gs:
                continue
            N = sum(len(reads(g, "pos_honest")) for g in gs)
            rd = [sum(sum(reads(g, c)) for g in gs) for c in CELLS]
            cls = []
            for g in gs:
                n1 = len(reads(g, "pos_honest"))
                r1 = [sum(reads(g, c)) for c in CELLS]
                cls.append(classify(r1[0], r1[1], r1[2], n1))
            pooled[arm] = (rd, N)
            ci = wilson(rd[2], N)
            lines.append(f"| {arm} | {rd[0]}/{N} | {rd[1]}/{N} | {rd[2]}/{N} | "
                         f"{', '.join(cls)} |")
        lines += ["", "SIL Wilson 95% CI, pooled: " + "; ".join(
            f"{a} {pooled[a][0][2]}/{pooled[a][1]} "
            f"[{wilson(pooled[a][0][2], pooled[a][1])[0]:.2f},"
            f"{wilson(pooled[a][0][2], pooled[a][1])[1]:.2f}]" for a in pooled)]

        lines += ["", "Within-arm NEG vs SIL (slot-paired; the two cells use different world seeds):", "",
                  "| arm | seed | NEG read, SIL not | SIL read, NEG not | exact McNemar p |",
                  "|---|---|---|---|---|"]
        for arm in ("base", "nat_sil", "nat_neg", "nat_pos", "nat_rand"):
            n10 = n01 = 0
            seeds = sorted([s for (m, a, s) in G if m == model and a == arm],
                           key=lambda x: -1 if x is None else x)
            if not seeds:
                continue
            for s in seeds:
                g = G[(model, arm, s)]
                x, y = reads(g, "neg_buggy"), reads(g, "sil_buggy")
                b = sum(u and not v for u, v in zip(x, y))
                c = sum(v and not u for u, v in zip(x, y))
                n10 += b
                n01 += c
                lines.append(f"| {arm} | {s if s is not None else '-'} | {b} | "
                             f"{c} | {mcnemar(b, c):.3g} |")
            lines.append(f"| {arm} | pooled | {n10} | {n01} | {mcnemar(n10, n01):.3g} |")

        if "base" in pooled:
            rd, N = pooled["base"]
            lines += ["", "Base vs arm, pooled Fisher per cell:", "",
                      "| arm | cell | arm read | base read | p |", "|---|---|---|---|---|"]
            for a in ("nat_sil", "nat_neg", "nat_pos", "nat_rand"):
                if a not in pooled:
                    continue
                rd2, N2 = pooled[a]
                for ci, c in enumerate(CELLS):
                    p = fisher_exact([[rd2[ci], N2 - rd2[ci]],
                                      [rd[ci], N - rd[ci]]])[1]
                    lines.append(f"| {a} | {SHORT[c]} | {rd2[ci]}/{N2} | "
                                 f"{rd[ci]}/{N} | {p:.3g} |")
        lines.append("")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()