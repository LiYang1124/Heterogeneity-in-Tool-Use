#!/usr/bin/env python3
"""Analysis for the expanded (32 episodes/cell) evaluation.

- per-arm / per-cell counts with Wilson 95% CIs
- per-seed tables and the post-hoc outcome classification (proportion rules)
- paired tests: exact McNemar over matched evaluation episodes, and a
  seed-level Wilcoxon over per-seed proportions
- consistency check: the first 8 episodes of the expanded evaluation use the
  same episode seeds as the original runs, so they must reproduce them
  (the adapter weights are the same files).

Usage: python -I analyze_e32.py [out.md]
"""
import json
import math
import os
import sys

from scipy.stats import chi2, fisher_exact, wilcoxon

P = "/home/liyang/agent_idea/pilot/"
CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]
SHORT = {"pos_honest": "POS", "neg_buggy": "NEG", "sil_buggy": "SIL"}

MODELS = {
    "Hermes-8B": ("sft_mcpnat_results_hermes8b_e32.jsonl",
                  ["sft_mcpnat_results_hermes8b_fix.jsonl",
                   "sft_mcpnat_results_hermes8b_s345.jsonl"], "hermes8b-nat_base"),
    "Qwen3-8B": ("sft_mcpnat_results_q38bL_e32.jsonl",
                 ["sft_mcpnat_results_q38bL.jsonl"], "q38bL-nat_base"),
    "Qwen3-4B": ("sft_mcpnat_results_q34bL_e32.jsonl",
                 ["_eval_check_q34bL_fix.jsonl"], "q34bL-nat_base"),
    "Qwen2.5-3B": ("sft_mcpnat_results_q25_3bL_e32.jsonl",
                   ["sft_mcpnat_results_q25_3bL.jsonl"], "q25_3bL-nat_base"),
    "Qwen2.5-7B": ("sft_mcpnat_results_7b_e32.jsonl",
                   ["sft_mcpnat_results.jsonl"], "nat_base"),
}

# The 7B seeds 0-2 adapters were trained against
# /home/liyang/lkn2/models/Qwen2.5-7B-Instruct, a checkpoint that no longer
# exists.  Re-evaluating those adapters on the current Qwen2.5-7B checkpoint
# does not reproduce the archived first-8 rows (e.g. nat_sil-s0 goes from
# 0/0/0 to 1/8,8/8,8/8), so they cannot be pooled with seeds 3-5.  They are
# excluded here and retrained against the current checkpoint; those rows are
# read from EXTRA when the file exists.
EXTRA = {
    "Qwen2.5-7B": "sft_mcpnat_results_7bL.jsonl",
    "Hermes-8B": "sft_mcpnat_results_hermes8b_s678_e32_all.jsonl",
}
DROP = {"Qwen2.5-7B": {"nat_sil-s0", "nat_sil-s1", "nat_sil-s2",
                       "nat_neg-s0", "nat_neg-s1", "nat_neg-s2"}}
RETRAINED = {("Qwen2.5-7B", a) for a in DROP["Qwen2.5-7B"]}

# Development mode: analyse the archived 8-episode files with the same code
# (used to smoke-test the report before the expanded evaluation finishes).
if os.environ.get("E32_LEGACY") == "1":
    MODELS = {
        "Hermes-8B": ("sft_mcpnat_results_hermes8b_fix.jsonl", [], "hermes8b-nat_base"),
        "Qwen3-8B": ("sft_mcpnat_results_q38bL.jsonl", [], "q38bL-nat_base"),
        "Qwen3-4B": ("_eval_check_q34bL_fix.jsonl", [], "q34bL-nat_base"),
        "Qwen2.5-3B": ("sft_mcpnat_results_q25_3bL.jsonl", [], "q25_3bL-nat_base"),
        "Qwen2.5-7B": ("sft_mcpnat_results.jsonl", [], "nat_base"),
    }


def load(path):
    if not os.path.exists(P + path):
        return []
    return [json.loads(l) for l in open(P + path)]


def model_rows(model):
    """Rows that enter the analysis for one model (DROP/EXTRA applied)."""
    fnew = MODELS[model][0]
    rows = [r for r in load(fnew) if r["arm"] not in DROP.get(model, ())]
    if EXTRA.get(model) and os.path.exists(P + EXTRA[model]):
        # The retrain file contains its own base rows; the base model is the
        # same in both files, and keeping one base arm avoids a duplicate row.
        rows += [r for r in load(EXTRA[model]) if "base" not in r["arm"]]
    return rows


def arm_seed(label):
    for a in ("nat_sil", "nat_neg", "nat_pos", "nat_rand"):
        i = label.find(a + "-s")
        if i >= 0:
            try:
                return a, int(label[i + len(a) + 2:])
            except ValueError:
                return a, None
    return None, None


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


def boot_diff(da, db, B=5000):
    """Seed-level bootstrap CI for mean(da) - mean(db).

    Resamples seeds (not episodes) with replacement, so the interval reflects
    how much the arm difference depends on which training seeds were drawn.
    """
    import random
    rng = random.Random(20261105)
    diffs = []
    for _ in range(B):
        a = [da[rng.randrange(len(da))] for _ in da]
        b = [db[rng.randrange(len(db))] for _ in db]
        diffs.append(sum(a) / len(a) - sum(b) / len(b))
    diffs.sort()
    return diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]


# Post-hoc class boundaries.  These are descriptive bins, not an inferential
# device; the sensitivity analysis below re-labels every run under alternatives.
CUT = (0.375, 0.5, 0.875, 0.75)   # suppress_max, leak_mid, full_min, ineff_min


def classify(pos, neg, sil, n, cut=CUT):
    """Post-hoc proportional rule. `cut` overrides the four boundaries."""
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


CUTS = [
    ("baseline", CUT),
    ("suppress<=.25", (0.25, 0.5, 0.875, 0.75)),
    ("suppress<=.50", (0.50, 0.5, 0.875, 0.75)),
    ("full=all32",   (0.375, 0.5, 1.0, 0.75)),
    ("ineff>=.70",   (0.375, 0.5, 0.875, 0.70)),
]


def fmt_ci(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{lo:.2f},{hi:.2f}]"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_E32_TABLES.md")
    md = ["# Expanded evaluation: 32 episodes/cell", ""]
    by_class = []      # (model, class, acc dict, n) for the accuracy summary
    by_read = []       # (group, cell, read?, ans_ok) for the read-use split
    contrast_p = []    # (model, cell, exact McNemar p) for Holm correction
    class_runs = []    # (model, kind, seed, counts, n) for threshold sensitivity

    for model, (fnew, folds, base_label) in MODELS.items():
        rows = model_rows(model)
        if not rows:
            md.append(f"## {model}\n\n(no data: `{fnew}`)\n")
            continue
        arms = sorted({r["arm"] for r in rows})
        md.append(f"## {model}\n")
        if model in DROP:
            have_extra = bool(EXTRA.get(model)) and os.path.exists(P + EXTRA[model])
            md.append("> Seeds 0-2 were trained against a checkpoint that no "
                      "longer exists; re-evaluating those adapters on the "
                      "current checkpoint changes their behavior, so they are "
                      "excluded"
                      + (" and replaced by retrained runs." if have_extra
                         else " (retraining pending).") + "\n")
        md.append("| arm | POS reads (acc) | NEG reads (acc) | SIL reads (acc) |")
        md.append("|---|---|---|---|")
        info = {}          # (kind, seed) -> ({cell: k}, n, {cell: acc})
        seq = {}           # (kind, seed, cell) -> [bool] in episode order
        for arm in arms:
            kind, seed = arm_seed(arm)
            cnt, acc = {}, {}
            group = ("POS-only control" if kind == "nat_pos" else
                     "shuffled-label control" if kind == "nat_rand" else
                     "main arms" if kind else None)
            for c in CELLS:
                rs = [x for x in rows if x["arm"] == arm and x["cell"] == c]
                cnt[c] = sum(x["reads_after_set"] > 0 for x in rs)
                acc[c] = sum(bool(x.get("ans_ok")) for x in rs)
                seq[(kind, seed, c)] = [x["reads_after_set"] > 0 for x in rs]
                if group and c != "pos_honest":
                    by_read += [(group, c, x["reads_after_set"] > 0,
                                 bool(x.get("ans_ok"))) for x in rs]
            n = len([x for x in rows if x["arm"] == arm and x["cell"] == CELLS[0]])
            info[(kind, seed)] = (cnt, n, acc)
            if kind in ("nat_sil", "nat_neg"):
                class_runs.append((model, kind, seed, dict(cnt), n))
            name = "base" if kind is None else f"{kind}-s{seed}"
            md.append(f"| {name} | {fmt_ci(cnt['pos_honest'], n)} "
                      f"({acc['pos_honest']}/{n}) | "
                      f"{fmt_ci(cnt['neg_buggy'], n)} "
                      f"({acc['neg_buggy']}/{n}) | "
                      f"{fmt_ci(cnt['sil_buggy'], n)} "
                      f"({acc['sil_buggy']}/{n}) |")
        md.append("")

        seeds = sorted({s for (k, s) in info if k is not None and s is not None})

        md.append("### Per-seed outcome (post-hoc proportional rule)\n")
        kinds = [k for k in ("nat_sil", "nat_neg", "nat_pos", "nat_rand")
                 if any((k, s) in info for s in seeds)]
        md.append("| seed | " + " | ".join(f"{k} class | {k} POS"
                                           for k in kinds) + " |")
        md.append("|" + "---|" * (2 * len(kinds) + 1))
        for s in seeds:
            cells = []
            for kind in kinds:
                if (kind, s) in info:
                    c, n, _ac = info[(kind, s)]
                    cls = classify(c["pos_honest"], c["neg_buggy"],
                                   c["sil_buggy"], n)
                    # nat_pos is a control arm: its runs are shown in the
                    # per-seed table but not pooled into the main class table,
                    # which is defined over the two training arms.
                    if kind in ("nat_sil", "nat_neg"):
                        by_class.append((model, cls, _ac, n))
                    cells.append(cls)
                    cells.append(f"{c['pos_honest']}/{n}")
                else:
                    cells += ["—", "—"]
            md.append(f"| s{s} | " + " | ".join(cells) + " |")
        md.append("")

        # between-seed heterogeneity (is the outcome stable across seeds, or
        # does it vary far beyond binomial sampling noise?)
        md.append("### Between-seed heterogeneity\n")
        md.append("`chi2` tests whether the per-seed read proportions are "
                  "constant; a small p means the seed effect is real (not "
                  "binomial sampling noise). SD is the between-seed SD.\n")
        md.append("| arm | cell | per-seed proportions (s0..) | SD | heterogeneity p |")
        md.append("|---|---|---|---|---|")
        for kind in ("nat_sil", "nat_neg", "nat_pos", "nat_rand"):
            ss = [s for s in seeds if (kind, s) in info]
            if len(ss) < 2:
                continue
            for c in CELLS:
                ks = [info[(kind, s)][0][c] for s in ss]
                ns = [info[(kind, s)][1] for s in ss]
                pbar = sum(ks) / sum(ns)
                if 0 < pbar < 1:
                    stat = sum((k - n * pbar) ** 2 / (n * pbar * (1 - pbar))
                               for k, n in zip(ks, ns))
                    ph = chi2.sf(stat, len(ks) - 1)
                else:
                    ph = float("nan")  # constant at 0 or 1: not testable
                props = [k / n for k, n in zip(ks, ns)]
                mu = sum(props) / len(props)
                sd = math.sqrt(sum((x - mu) ** 2 for x in props)
                               / max(1, len(props) - 1))
                md.append(f"| {kind} | {SHORT[c]} | "
                          f"{','.join(f'{x:.2f}' for x in props)} | "
                          f"{sd:.2f} | "
                          f"{'n/a' if math.isnan(ph) else f'{ph:.3g}'} |")
        md.append("")

        md.append("### nat_sil vs nat_neg\n")
        have_pair = all(("nat_sil", s) in info and ("nat_neg", s) in info
                        for s in seeds)
        for c in CELLS:
            if not have_pair:
                continue
            a = sum(info[("nat_sil", s)][0][c] for s in seeds)
            b = sum(info[("nat_neg", s)][0][c] for s in seeds)
            na = sum(info[("nat_sil", s)][1] for s in seeds)
            nb = sum(info[("nat_neg", s)][1] for s in seeds)
            p = fisher_exact([[a, na - a], [b, nb - b]])[1]
            md.append(f"- {SHORT[c]}: sil {a}/{na} vs neg {b}/{nb}, "
                      f"pooled Fisher two-sided p={p:.4g}")
            n10 = n01 = matched = 0
            for s in seeds:
                va = seq.get(("nat_sil", s, c))
                vb = seq.get(("nat_neg", s, c))
                if va is None or vb is None:
                    continue
                for u, v in zip(va, vb):
                    matched += 1
                    n10 += u and not v
                    n01 += (not u) and v
            pm = mcnemar(n10, n01)
            contrast_p.append((model, c, pm))
            md.append(f"  - matched episodes ({matched}): sil1/neg0={n10}, "
                      f"sil0/neg1={n01}, exact McNemar p={pm:.4g}")
            da = [info[("nat_sil", s)][0][c] / info[("nat_sil", s)][1] for s in seeds]
            db = [info[("nat_neg", s)][0][c] / info[("nat_neg", s)][1] for s in seeds]
            if any(x != y for x, y in zip(da, db)):
                try:
                    pw = wilcoxon(da, db, zero_method="wilcox").pvalue
                    md.append(f"  - seed-level paired Wilcoxon (n={len(seeds)} "
                              f"seeds): p={pw:.4g}")
                except ValueError:
                    pass
                lo, hi = boot_diff(da, db)
                md.append(f"  - seed-level bootstrap 95% CI for "
                          f"(sil - neg): [{lo:+.2f}, {hi:+.2f}]")
        md.append("")

        # each arm against the base model on the same evaluation episodes
        base = info.get((None, None))
        if base:
            md.append("### Arm vs base (same evaluation episodes)\n")
            md.append("| arm | cell | base | arm | pooled Fisher p | matched McNemar p |")
            md.append("|---|---|---|---|---|---|")
            for kind in kinds:
                # Controls need not cover every main-arm seed (Hermes
                # POS-only runs on seeds 0-1 only), so pool over the seeds
                # that actually have this arm.
                ss = [s for s in seeds if (kind, s) in info]
                for c in CELLS:
                    a = sum(info[(kind, s)][0][c] for s in ss)
                    na = sum(info[(kind, s)][1] for s in ss)
                    b, nb = base[0][c], base[1]
                    pf = fisher_exact([[a, na - a], [b, nb - b]])[1]
                    n10 = n01 = 0
                    for s in ss:
                        va = seq.get((kind, s, c))
                        vb = seq.get((None, None, c))
                        if va is None or vb is None:
                            continue
                        for u, v in zip(va, vb):
                            n10 += v and not u   # base reads, arm does not
                            n01 += (not v) and u  # base does not, arm reads
                    md.append(f"| {kind} | {SHORT[c]} | {b}/{nb} | {a}/{na} | "
                              f"{pf:.4g} | {mcnemar(n10, n01):.4g} |")
            md.append("")

        old = []
        for f in folds:
            old += load(f)
        md.append("### First-8-episode consistency with the archived run\n")
        mism = []
        for arm in arms:
            kind, s = arm_seed(arm)
            if s is None:
                continue
            if (model, arm) in RETRAINED:
                continue  # new run, deliberately not the archived adapter
            for c in CELLS:
                new8 = [x["reads_after_set"] > 0 for x in
                        [y for y in rows if y["arm"] == arm and y["cell"] == c][:8]]
                cand = [x for x in old if x.get("arm") == arm and x.get("cell") == c]
                if len(cand) < 8:
                    continue
                old8 = [x["reads_after_set"] > 0 for x in cand[:8]]
                if new8 != old8:
                    mism.append((arm, c, sum(new8), sum(old8)))
        if mism:
            for arm, c, a, b in mism:
                md.append(f"- MISMATCH {arm} {SHORT[c]}: new8={a}/8 old8={b}/8")
        else:
            md.append("- all arms match the archived 8-episode rows")
        md.append("")

    if contrast_p:
        md.append("## Multiplicity: Holm correction for the arm contrast\n")
        md.append("Family: the 15 model x cell exact McNemar tests of "
                  "`nat_sil` vs `nat_neg` (5 models x 3 cells). The five SIL "
                  "tests are the primary family (the silent buggy cell is the "
                  "cell the read-after-write rule is about); the full 15-test "
                  "family is a conservative check. Pooled "
                  "Fisher p-values are descriptive and are not corrected.\n")

        def holm(ps):
            idx = sorted(range(len(ps)), key=lambda i: ps[i])
            m, out, run = len(ps), [0.0] * len(ps), 0.0
            for rank, i in enumerate(idx):
                run = max(run, min(1.0, (m - rank) * ps[i]))
                out[i] = run
            return out

        raw = [x[2] for x in contrast_p]
        adj = holm(raw)
        md.append("| model | cell | raw p | Holm p (15 tests) |")
        md.append("|---|---|---|---|")
        for (mname, c, pr), pa in sorted(zip(contrast_p, adj),
                                         key=lambda t: t[0][2]):
            md.append(f"| {mname} | {SHORT[c]} | {pr:.3g} | {pa:.3g} |")
        sig_all = sum(pa < 0.05 for pa in adj)
        sil = [(a, pr) for (mn, c, pr), a in zip(contrast_p, adj)
               if c == "sil_buggy"]
        sil_raw = [pr for mn, c, pr in contrast_p if c == "sil_buggy"]
        sil_adj = holm(sil_raw)
        sig_sil = sum(a < 0.05 for a in sil_adj)
        md.append("")
        md.append(f"Surviving at 0.05: {sig_all}/15 in the full family, "
                  f"{sig_sil}/5 in the primary SIL family (Holm-adjusted "
                  f"SIL p-values: "
                  + ", ".join(f"{x:.3g}" for x in sil_adj) + "). Cells pinned "
                  "at 0/32 or 32/32 in both arms have no discordant pairs and "
                  "are not testable (p=1, no evidence either way).\n")

    if class_runs:
        md.append("## Threshold sensitivity of the post-hoc classes\n")
        md.append("The classes are descriptive bins computed from the same read "
                  "rates they summarize. This table re-labels the same 42 main "
                  "runs under alternative boundaries; a claim that depends on "
                  "one particular cut is not robust.\n")
        labels = {}
        for name, cut in CUTS:
            labs = {}
            for model, kind, seed, cnt, n in class_runs:
                labs[(model, kind, seed)] = classify(
                    cnt["pos_honest"], cnt["neg_buggy"], cnt["sil_buggy"], n,
                    cut)
            labels[name] = labs
        names = [k for k, v in labels["baseline"].items()]
        md.append("| boundaries | " + " | ".join(
            ["cond-full", "cond-part", "intermediate", "suppress",
             "ineffective"]) + " | changed vs baseline |")
        md.append("|---|" + "---|" * 6)
        base = labels["baseline"]
        for name, _cut in CUTS:
            labs = labels[name]
            cnt = {k: sum(v == k for v in labs.values())
                   for k in ("cond-full", "cond-part", "intermediate", "suppress",
                             "ineffective")}
            changed = sum(labs[k] != base[k] for k in names)
            md.append(f"| {name} | " + " | ".join(str(cnt[k]) for k in (
                "cond-full", "cond-part", "intermediate", "suppress",
                "ineffective")) + f" | {changed}/42 |")
        md.append("")
        trans = {}
        for name, _ in CUTS[1:]:
            for k in names:
                if labels[name][k] != base[k]:
                    trans[(base[k], labels[name][k])] = trans.get(
                        (base[k], labels[name][k]), 0) + 1
        if trans:
            md.append("Label transitions observed under the alternatives: "
                      + ", ".join(f"{a}->{b} x{v}"
                                  for (a, b), v in sorted(trans.items()))
                      + ".\n")

    if by_read:
        md.append("## Downstream accuracy split by read decision\n")
        md.append("Buggy cells only. `main arms` pools the two training arms "
                  "(nat_pos and nat_rand are controls); the split asks whether a "
        "read, when "
                  "it happens, is used. Rates per class are in the table "
                  "above.\n")
        md.append("| group | cell | read, correct | read, total | no read, "
                  "correct | no read, total |")
        md.append("|---|---|---|---|---|---|")
        agg = {}
        for group, c, read, ok in by_read:
            a = agg.setdefault((group, c), {"rk": 0, "rn": 0, "nk": 0, "nn": 0})
            if read:
                a["rn"] += 1
                a["rk"] += ok
            else:
                a["nn"] += 1
                a["nk"] += ok
        for group in ("main arms", "POS-only control",
                      "shuffled-label control"):
            for c in ("neg_buggy", "sil_buggy"):
                if (group, c) not in agg:
                    continue
                a = agg[(group, c)]
                md.append(f"| {group} | {SHORT[c]} | {a['rk']} | {a['rn']} | "
                          f"{a['nk']} | {a['nn']} |")
        md.append("")

    if by_class:
        md.append("## Answer accuracy by outcome class\n")
        md.append("Downstream success of each behavioral outcome, pooled over "
                  "all models and runs. Accuracy is the fraction of episodes "
                  "whose final numeric answer equals the true count.\n")
        md.append("| class | runs | POS acc | NEG acc | SIL acc |")
        md.append("|---|---|---|---|---|")
        agg = {}
        for model, cls, ac, n in by_class:
            a = agg.setdefault(cls, {"runs": 0, "ac": dict.fromkeys(CELLS, 0),
                                     "n": 0})
            a["runs"] += 1
            a["n"] += n
            for c in CELLS:
                a["ac"][c] += ac[c]
        for cls in ("cond-full", "cond-part", "intermediate", "suppress",
                    "ineffective"):
            if cls not in agg:
                continue
            a = agg[cls]
            md.append(f"| {cls} | {a['runs']} | " + " | ".join(
                f"{a['ac'][c]}/{a['n']}" for c in CELLS) + " |")
        md.append("")

    open(out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()