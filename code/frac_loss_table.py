#!/usr/bin/env python3
"""Terminal loss vs the entropy floor of each demonstration distribution.

For the filesystem family, the paired arm's demonstrations are deterministic
(floor 0); the shuffled arm's read decision is a fair coin per demo; the
fractional arms flip the paired decision with probability f.  Because a
demonstration carries only ~40 supervised tokens, one fair bit costs ~0.017
nats/token, so the shuffled arm's terminal loss is not evidence of a failed
optimizer: it is approximately the entropy of the data it was given.

Writes idea-stage/PRIOR_SHIFT_FRAC_LOSSES.md and frac_losses.json.
"""
import importlib.util
import json
import os
import re

P = "/home/liyang/agent_idea/pilot/"
OUT_MD = "/home/liyang/agent_idea/idea-stage/PRIOR_SHIFT_FRAC_LOSSES.md"
OUT_JSON = "/home/liyang/agent_idea/idea-stage/frac_losses.json"
FRAC = {"nat_sil": 0.0, "nat_frac250": 0.25, "nat_frac375": 0.375,
        "nat_rand": 0.5}


def split_label(label):
    model, rest = label.split("-", 1)
    if rest == "nat_base":
        return model, "base", None
    if "-s" not in rest:
        return model, rest, None
    arm, seed = rest.rsplit("-s", 1)
    try:
        return model, arm, int(seed)
    except ValueError:
        return model, rest, None


def parse_logs():
    """label -> terminal loss (last 'loss a -> b' line wins)."""
    out = {}
    pat = re.compile(r"^\[([^\]]+)\] loss [\d.]+ -> ([\d.]+)", re.M)
    for fn in sorted(os.listdir(P)):
        if not fn.startswith("_log_") or not fn.endswith(".log"):
            continue
        try:
            txt = open(P + fn, errors="ignore").read()
        except OSError:
            continue
        for label, loss in pat.findall(txt):
            out[label.replace("--", "-")] = float(loss)
    return out


def full_losses():
    """(arm, seed) -> per-example loss over all 256 demonstrations."""
    out = {}
    fn = P + "_fullloss.jsonl"
    if not os.path.exists(fn):
        return out
    for line in open(fn):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        model, arm, seed = split_label(d["label"])
        out[(arm, seed)] = d["loss_per_example"]
    return out


def main():
    logs = parse_logs()
    full = full_losses()
    # Importing frac_probe loads only the tokenizer and gives the floor.
    spec = importlib.util.spec_from_file_location("fp", P + "frac_probe.py")
    fp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp)
    floors = {arm: fp.floor(arm) for arm in FRAC}

    rows = []
    for label, loss in logs.items():
        model, arm, seed = split_label(label)
        if model not in ("fs3b", "fs3bR") or arm not in FRAC:
            continue
        d = floors[arm]
        rows.append({
            "model": "fs3b",
            "arm": arm,
            "seed": seed,
            "frac": FRAC[arm],
            "loss": loss,
            "full": full.get((arm, seed)),
            "floor_demo": d["floor_per_demo_mean"],
            "floor_token": d["floor_rational"],
            "pos_read": d["pos_read"],
            "sil_read": d["sil_read"],
            "sup_tokens": d["sup_tokens_mean"],
        })
    # Prefer the corrected shuffled label if both spellings appear.
    seen = {}
    for r in rows:
        seen[(r["arm"], r["seed"])] = r
    rows = sorted(seen.values(), key=lambda r: (r["frac"], r["seed"] or -1))

    lines = ["# Fractional-pairing control: terminal loss and entropy floor", "",
             "Filesystem family, Qwen2.5-3B.  The floor is the Bayes-optimal",
             "token-level loss of the demonstration distribution: a paired",
             "demonstration is deterministic (0); a shuffled read decision is",
             "one fair bit spread over ~40 supervised tokens.  The",
             "demo-averaged floor averages each demonstration's per-token",
             "cross-entropy equally, matching the full-set loss; the",
             "token-weighted variant weights all tokens equally.  A ratio",
             "near 1 means the loss is of the scale of the demonstration",
             "entropy, not that the optimizer has reached the population",
             "optimum.", "",
             "| arm | flip f | seed | terminal loss | full-set loss | floor (demo-averaged) | floor (token-weighted) | full / demo-averaged floor |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ratio = (r["full"] / r["floor_demo"]
                 if r["full"] is not None and r["floor_demo"] else float("nan"))
        fl = f"{r['full']:.4f}" if r["full"] is not None else "-"
        lines.append(
            f"| {r['arm']} | {r['frac']:.3f} | {r['seed']} | {r['loss']:.4f} | "
            f"{fl} | {r['floor_demo']:.4f} | {r['floor_token']:.4f} | {ratio:.2f} |")
    lines += ["", "Demonstration entropy by arm:", "",
              "| arm | flip f | POS read | SIL read | supervised tokens | floor (per-demo) |",
              "|---|---|---|---|---|---|"]
    for arm, d in floors.items():
        lines.append(f"| {arm} | {FRAC[arm]:.3f} | {d['pos_read']}/128 | "
                     f"{d['sil_read']}/128 | {d['sup_tokens_mean']:.1f} | "
                     f"{d['floor_per_demo_mean']:.4f} |")
    open(OUT_MD, "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(OUT_JSON, "w"), indent=2)
    print("\n".join(lines))
    print(f"\nwritten: {OUT_MD}\nwritten: {OUT_JSON}")


if __name__ == "__main__":
    main()