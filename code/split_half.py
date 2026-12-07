#!/usr/bin/env python3
"""Split-half label stability and held-out SIL accuracy, 48 main runs."""
import json, os, collections

P = "/home/liyang/agent_idea/pilot/"
MODELS = {
    "Hermes-8B": ("sft_mcpnat_results_hermes8b_e32.jsonl",
                  "sft_mcpnat_results_hermes8b_s678_e32_all.jsonl"),
    "Qwen3-8B": ("sft_mcpnat_results_q38bL_e32.jsonl", None),
    "Qwen3-4B": ("sft_mcpnat_results_q34bL_e32.jsonl", None),
    "Qwen2.5-3B": ("sft_mcpnat_results_q25_3bL_e32.jsonl", None),
    "Qwen2.5-7B": ("sft_mcpnat_results_7b_e32.jsonl",
                   "sft_mcpnat_results_7bL.jsonl"),
}
DROP = {"Qwen2.5-7B": {"nat_sil-s0", "nat_sil-s1", "nat_sil-s2",
                       "nat_neg-s0", "nat_neg-s1", "nat_neg-s2"}}
CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]


def load(path):
    if not path or not os.path.exists(P + path):
        return []
    return [json.loads(l) for l in open(P + path)]


def rows_for(model):
    fnew, fextra = MODELS[model]
    rows = [r for r in load(fnew) if r["arm"] not in DROP.get(model, ())]
    if fextra:
        rows += [r for r in load(fextra) if "base" not in r["arm"]]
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


def rate(rs, cell):
    xs = [r for r in rs if r["cell"] == cell]
    return sum(x["reads_after_set"] for x in xs) / len(xs) if xs else 0.0


def label(pos, neg, sil):
    if pos <= 0.375 and neg > 0.5 and sil > 0.5:
        return "cond-full" if (pos == 0 and neg >= 0.875 and sil >= 0.875) else "cond-part"
    if pos <= 0.375 and (neg <= 0.5 or sil <= 0.5):
        return "suppress"
    if pos >= 0.75:
        return "ineffective"
    return "intermediate"


def main():
    agree = total = 0
    acc = collections.defaultdict(lambda: [0, 0])
    per_run = []
    for model in MODELS:
        rows = rows_for(model)
        G = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            a, s = arm_seed(r["arm"])
            if a not in ("nat_sil", "nat_neg"):
                continue
            G[(a, s)][r["cell"]].append(r)
        for key, g in sorted(G.items()):
            if any(len(g[c]) != 32 for c in CELLS):
                continue
            first = {c: g[c][:16] for c in CELLS}
            last = {c: g[c][16:] for c in CELLS}
            fl = label(rate(first["pos_honest"], "pos_honest"),
                       rate(first["neg_buggy"], "neg_buggy"),
                       rate(first["sil_buggy"], "sil_buggy"))
            full = label(rate(g["pos_honest"], "pos_honest"),
                         rate(g["neg_buggy"], "neg_buggy"),
                         rate(g["sil_buggy"], "sil_buggy"))
            total += 1
            agree += (fl == full)
            acc[fl][0] += sum(x["ans_ok"] for x in last["sil_buggy"])
            acc[fl][1] += len(last["sil_buggy"])
            acc[fl + ":POS"][0] += sum(x["ans_ok"] for x in last["pos_honest"])
            acc[fl + ":POS"][1] += len(last["pos_honest"])
            per_run.append((fl, sum(x["ans_ok"] for x in last["sil_buggy"]) / 16.0))
    print("runs", total, "label agreement", agree, f"{agree}/{total}")
    for k in ("cond-full", "cond-part", "suppress", "ineffective", "intermediate"):
        a, n = acc[k]
        pa, pn = acc[k + ":POS"]
        print(k, "runs", n // 16, "held-out SIL", f"{a}/{n}",
              "held-out POS", f"{pa}/{pn}")
    from scipy.stats import mannwhitneyu
    cond = [v for k, v in per_run if k in ("cond-full", "cond-part")]
    supp = [v for k, v in per_run if k == "suppress"]
    print("conditional runs", len(cond), "mean", sum(cond) / len(cond))
    print("suppress runs", len(supp), "mean", sum(supp) / len(supp))
    print("Mann-Whitney p", mannwhitneyu(cond, supp, alternative="two-sided").pvalue)


if __name__ == "__main__":
    main()