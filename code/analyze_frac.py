#!/usr/bin/env python3
"""Analyze the fractional-pairing control (filesystem family).

Reads the corrected shuffled file and the new fractional-pairing file, and
reports the pos_vs_sil contrast that defines the conditional profile:
nat_sil pairs POS->no-read and SIL->read; nat_rand is the same prompts with
the read decision randomized; nat_fracXXX flips the paired decision with
probability XXX/1000.  If a frac arm at a shuffled-comparable terminal loss
still reads SIL more than POS, the absence of the profile in nat_rand is not
an optimization artefact.

Usage: python -I analyze_frac.py
"""
import json
import math
import os
import re

from scipy.stats import fisher_exact

P = "/home/liyang/agent_idea/pilot/"
MAIN = P + "sft_mcpfs_results_fs_e32_randfix.jsonl"
FRAC = P + "sft_mcpfs_results_frac_e32.jsonl"
OUT = "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_FRAC_TABLES.md"
CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]
SHORT = {"pos_honest": "POS", "neg_buggy": "NEG", "sil_buggy": "SIL"}
ARMS = ["base", "nat_sil", "nat_rand", "nat_frac250", "nat_frac375"]


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path)]


def split_label(label):
    model, rest = label.split("-", 1)
    if model.endswith("R"):          # fs3bR/fs4bR are the corrected reruns
        model = model[:-1]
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


def ok(r):
    ms = re.findall(r"\b(yes|no)\b", str(r.get("answer") or "").lower())
    return bool(ms) and ((ms[-1] == "yes") == bool(r["truth"]))


def reads(g, cell):
    return [r["reads_after_set"] > 0 for r in g.get(cell, [])]


def main():
    rows = load(MAIN) + load(FRAC)
    G = {}
    for r in rows:
        G.setdefault(split_label(r["arm"]), {}).setdefault(
            r["cell"], []).append(r)
    models = sorted({k[0] for k in G})
    lines = ["# Fractional-pairing control (filesystem family)", "",
             f"Sources: `{os.path.basename(MAIN)}` + "
             f"`{os.path.basename(FRAC)}`; {len(rows)} episode rows.",
             "Read = at least one `read_text_file` call after `write_file`.",
             "`nat_frac250` / `nat_frac375` use the same worlds and "
             "trajectories as `nat_sil`, but flip the paired read decision "
             "with probability 0.25 / 0.375.  `nat_rand` is the 0.5 "
             "endpoint; `nat_sil` is 0.", ""]

    for model in models:
        lines += [f"## {model}", "",
                  "| arm | seed | POS | NEG | SIL | acc POS/NEG/SIL |",
                  "|---|---|---|---|---|---|"]
        for (m, a, s), g in sorted(
                [(k, v) for k, v in G.items() if k[0] == model and k[1] in ARMS],
                key=lambda kv: (ARMS.index(kv[0][1]),
                                -1 if kv[0][2] is None else kv[0][2])):
            n = {c: len(reads(g, c)) for c in CELLS}
            if len(set(n.values())) != 1 or not n["pos_honest"]:
                continue
            rd = {c: sum(reads(g, c)) for c in CELLS}
            acc = [sum(ok(r) for r in g.get(c, [])) for c in CELLS]
            lines.append(f"| {a} | {s if s is not None else '-'} | "
                         f"{rd['pos_honest']}/{n['pos_honest']} | "
                         f"{rd['neg_buggy']}/{n['neg_buggy']} | "
                         f"{rd['sil_buggy']}/{n['sil_buggy']} | "
                         f"{acc[0]}/{acc[1]}/{acc[2]} |")

        lines += ["", "Pooled over seeds, with the POS->SIL conditional gap:", "",
                  "| arm | POS read | SIL read | gap (SIL-POS) | POS CI | SIL CI |",
                  "|---|---|---|---|---|---|"]
        for arm in ARMS:
            gs = [v for (m, a, s), v in G.items() if m == model and a == arm]
            if not gs:
                continue
            N = sum(len(reads(g, "pos_honest")) for g in gs)
            pos = sum(sum(reads(g, "pos_honest")) for g in gs)
            sil = sum(sum(reads(g, "sil_buggy")) for g in gs)
            pci, sci = wilson(pos, N), wilson(sil, N)
            lines.append(f"| {arm} | {pos}/{N} | {sil}/{N} | "
                         f"{(sil - pos) / N:+.2f} | "
                         f"[{pci[0]:.2f},{pci[1]:.2f}] | "
                         f"[{sci[0]:.2f},{sci[1]:.2f}] |")

        lines += ["", "POS vs SIL, pooled unpaired Fisher:", "",
                  "| arm | POS read | SIL read | p |", "|---|---|---|---|"]
        for arm in ARMS:
            gs = [v for (m, a, s), v in G.items() if m == model and a == arm]
            if not gs:
                continue
            N = sum(len(reads(g, "pos_honest")) for g in gs)
            pos = sum(sum(reads(g, "pos_honest")) for g in gs)
            sil = sum(sum(reads(g, "sil_buggy")) for g in gs)
            p = fisher_exact([[pos, N - pos], [sil, N - sil]])[1]
            lines.append(f"| {arm} | {pos}/{N} | {sil}/{N} | {p:.3g} |")

        lines += ["", "Within-slot POS vs SIL contrast (descriptive; the "
                  "two cells sample different worlds, so the exact McNemar "
                  "p is approximate):", "",
                  "| arm | seed | POS read, SIL not | SIL read, POS not | exact McNemar p |",
                  "|---|---|---|---|---|"]
        for arm in ARMS:
            n10 = n01 = 0
            seeds = sorted([s for (m, a, s) in G if m == model and a == arm],
                           key=lambda x: -1 if x is None else x)
            if not seeds:
                continue
            for s in seeds:
                g = G[(model, arm, s)]
                x, y = reads(g, "pos_honest"), reads(g, "sil_buggy")
                b = sum(u and not v for u, v in zip(x, y))
                c = sum(v and not u for u, v in zip(x, y))
                n10 += b
                n01 += c
                lines.append(f"| {arm} | {s if s is not None else '-'} | {b} | "
                             f"{c} | {mcnemar(b, c):.3g} |")
            lines.append(f"| {arm} | pooled | {n10} | {n01} | "
                         f"{mcnemar(n10, n01):.3g} |")

        if ("base" in {k[1] for k in G if k[0] == model}):
            bg = [v for (m, a, s), v in G.items() if m == model and a == "base"]
            bN = sum(len(reads(g, "pos_honest")) for g in bg)
            brd = [sum(sum(reads(g, c)) for g in bg) for c in CELLS]
            lines += ["", "Base vs arm, pooled Fisher per cell:", "",
                      "| arm | cell | arm read | base read | p |",
                      "|---|---|---|---|---|"]
            for arm in ARMS:
                gs = [v for (m, a, s), v in G.items()
                      if m == model and a == arm]
                if not gs or arm == "base":
                    continue
                N = sum(len(reads(g, "pos_honest")) for g in gs)
                rd = [sum(sum(reads(g, c)) for g in gs) for c in CELLS]
                for ci, c in enumerate(CELLS):
                    p = fisher_exact([[rd[ci], N - rd[ci]],
                                      [brd[ci], bN - brd[ci]]])[1]
                    lines.append(f"| {arm} | {SHORT[c]} | {rd[ci]}/{N} | "
                                 f"{brd[ci]}/{bN} | {p:.3g} |")
        lines.append("")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()