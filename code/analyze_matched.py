#!/usr/bin/env python3
"""Matched-loss comparison: main arm at the shuffled arm's loss level.

The shuffled-label control ends at a higher training loss than the main arms,
so its failure could be optimization difficulty rather than the removal of
document-behaviour pairing.  Both arms were retrained with per-step loss
logging and checkpoints.  We match on the mean training loss of the last 20
steps (a smoothed level; a rolling-5 mean is dominated by rare spikes), then
evaluate the main-arm checkpoint closest to each shuffled run's terminal level.

Usage: python -I analyze_matched.py [out.md]
"""
import importlib.util
import json
import os
import sys

_spec = importlib.util.spec_from_file_location(
    "a32", "/home/liyang/agent_idea/pilot/analyze_e32.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

P = "/home/liyang/agent_idea/pilot/"
CELLS = ("pos_honest", "neg_buggy", "sil_buggy")
SAVE = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100,
        140, 200, 280, 400, 560)
W = 20  # smoothing window for the matched loss level


def smoothed(losses, step, w=W):
    lo = max(0, step - w)
    return sum(losses[lo:step]) / len(losses[lo:step])


def row_counts(rows, label):
    out = {}
    for c in CELLS:
        rs = [r for r in rows if r["arm"] == label and r["cell"] == c]
        out[c] = (sum(r["reads_after_set"] > 0 for r in rs),
                  sum(bool(r.get("ans_ok")) for r in rs), len(rs))
    return out


def load_rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path)]


def fmt_counts(cnt):
    reads = " / ".join(f"{cnt[c][0]}/{cnt[c][2]}" for c in CELLS)
    accs = " / ".join(f"{cnt[c][1]}/{cnt[c][2]}" for c in CELLS)
    cls = A.classify(cnt["pos_honest"][0], cnt["neg_buggy"][0],
                     cnt["sil_buggy"][0], cnt["pos_honest"][2])
    return reads, accs, cls


def shuffled_label(main_rows, rerun_rows, seed):
    """Prefer the retrained shuffled final (same run as the logged loss
    trace); fall back to the original main-table adapter.  Returns
    (label, rows)."""
    rerun = f"mlossr4b-nat_rand-s{seed}-step560"
    if any(r["arm"] == rerun for r in rerun_rows):
        return rerun, rerun_rows
    return f"q34bL-nat_rand-s{seed}", main_rows


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/liyang/agent_idea/idea-stage/MATCHED_LOSS_4B.md")
    ckpt_rows = load_rows(P + "sft_mcpnat_results_mloss4b_e32.jsonl")
    main_rows = load_rows(P + "sft_mcpnat_results_q34bL_e32.jsonl")

    md = ["# Matched-loss comparison (Qwen3-4B)", "",
          "Both arms use the same prompts, LoRA config and 560-step budget; "
          "they differ only in whether the read label is paired with the "
          "document. The loss level is the mean training loss over the 20 "
          "steps ending at the checkpoint (last 20 steps for a shuffled final). "
          "The shuffled value is a final adapter; the main value is a "
          "checkpoint on its trajectory.", ""]
    trajectory = []
    md += ["| seed | shuffled loss | matched main step | main loss | main reads "
           "POS/NEG/SIL | main class | shuffled reads POS/NEG/SIL | shuffled "
           "class |", "|---|---|---|---|---|---|---|---|"]
    for seed in range(3):
        lmain = P + f"adapters/losses_mloss4b-nat_sil_s{seed}.json"
        lrand = P + f"adapters/losses_mlossr4b-nat_rand_s{seed}.json"
        if not (os.path.exists(lmain) and os.path.exists(lrand)):
            md.append(f"| s{seed} | missing loss log | | | | | | |")
            continue
        Lm = json.load(open(lmain))["losses"]
        Lr = json.load(open(lrand))["losses"]
        target = smoothed(Lr, len(Lr))
        cand = []
        for name in os.listdir(P + "adapters"):
            pref = f"mloss4b-nat_sil-s{seed}-step"
            if not name.startswith(pref):
                continue
            step = int(name.rsplit("step", 1)[1])
            cand.append((abs(smoothed(Lm, step) - target), step))
        if not cand:
            md.append(f"| s{seed} | {target:.4g} | no checkpoints | | | | | |")
            continue
        _, step = min(cand)
        mval = smoothed(Lm, step)
        label = f"mloss4b-nat_sil-s{seed}-step{step:03d}"
        mc = row_counts(ckpt_rows, label)
        slabel, srows = shuffled_label(main_rows, ckpt_rows, seed)
        sc = row_counts(srows, slabel)
        if any(v[2] == 0 for v in mc.values()):
            md.append(f"| s{seed} | {target:.4g} | {step} | {mval:.4g} | "
                      "(not evaluated) | | | |")
        else:
            mr, _, mcls = fmt_counts(mc)
            sr, _, scls = fmt_counts(sc)
            md.append(f"| s{seed} | {target:.4g} | {step} | {mval:.4g} | "
                      f"{mr} | {mcls} | {sr} | {scls} |")
        trajectory.append((seed, step, target, Lm, mc, sc))

    md += ["", "Reads are POS / NEG / SIL; 32 episodes per cell. "
           "`class` uses the post-hoc proportional rule from `analyze_e32.py`.", ""]

    md += ["## Main-arm trajectory around the match", "",
           "| seed | step | smoothed loss | reads POS/NEG/SIL | correct "
           "POS/NEG/SIL | class |", "|---|---|---|---|---|---|"]
    for seed, step, target, Lm, mc, sc in trajectory:
        for st in SAVE:
            label = f"mloss4b-nat_sil-s{seed}-step{st:03d}"
            if not os.path.isdir(P + "adapters/" + label):
                continue
            cnt = row_counts(ckpt_rows, label)
            if any(v[2] == 0 for v in cnt.values()):
                continue
            reads, accs, cls = fmt_counts(cnt)
            mark = " **" if st == step else ""
            md.append(f"| s{seed}{mark} | {st} | {smoothed(Lm, st):.4g} | "
                      f"{reads} | {accs} | {cls} |")
    md += ["", "Bold marks the matched checkpoint.", ""]

    l12 = P + "adapters/losses_mlossr12-nat_rand_s1.json"
    if os.path.exists(l12):
        L12 = json.load(open(l12))["losses"]
        md += ["## Longer budget: shuffled seed 1, 1120 steps", "",
               "Same seed, prompts and optimizer, twice the step budget. "
               "Smoothed loss is the mean over the 20 steps ending at the "
               "checkpoint.", "",
               "| step | smoothed loss | reads POS/NEG/SIL | class |",
               "|---|---|---|---|"]
        for st in (560, 800, 1120):
            if st > len(L12):
                continue
            cnt = row_counts(ckpt_rows, f"mlossr12-nat_rand-s1-step{st:03d}")
            val = smoothed(L12, st)
            if any(v[2] == 0 for v in cnt.values()):
                md.append(f"| {st} | {val:.4g} | (not evaluated) | |")
            else:
                reads, _accs, cls = fmt_counts(cnt)
                md.append(f"| {st} | {val:.4g} | {reads} | {cls} |")
        md.append("")

    md += ["## Detail", ""]
    for seed, step, target, Lm, mc, sc in trajectory:
        md.append(f"### seed {seed} (shuffled loss {target:.4g}, matched step "
                  f"{step}, main loss {smoothed(Lm, step):.4g})\n")
        if any(v[2] == 0 for v in mc.values()):
            md.append("Main checkpoint not evaluated yet.\n")
            continue
        for name, cnt in (("main at matched loss", mc),
                          ("shuffled final", sc)):
            reads, accs, cls = fmt_counts(cnt)
            md.append(f"- **{name}** ({cls}): reads {reads}, correct {accs}")
        md.append("")

    with open(out_path, "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()