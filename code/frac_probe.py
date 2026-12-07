#!/usr/bin/env python3
"""Sanity-check the fractional-pairing arms and compute the loss floor.

No GPU and no model weights: only the tokenizer is loaded.  For each arm we
build the exact demonstration set the trainer would see and report

  - how many demos read in POS / SIL,
  - supervised tokens per demo,
  - the Bayes-optimal token-level loss of that demonstration distribution.

In the frac arms the read decision is a Bernoulli with probability `frac` of
being flipped away from the paired label.  Both branches have deterministic
continuations, so the only irreducible per-demo loss is -log(p_branch) at
the branch point, spread over the demo's supervised tokens.
"""
import importlib.util
import math
import os
import random

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_spec = importlib.util.spec_from_file_location(
    "mcpfs", "/home/liyang/agent_idea/pilot/sft_mcpfs.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

from transformers import AutoTokenizer

MODEL = "/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def choices(arm, n_pairs=128):
    """Replay the label RNG in build_demos: (is_pos, read_after)."""
    out = []
    if arm == "nat_sil":
        for _ in range(n_pairs):
            out.append((True, False))
            out.append((False, True))
        return out
    if arm == "nat_rand":
        lab = random.Random(4242)
        for _ in range(n_pairs):
            out.append((True, lab.random() < 0.5))
            out.append((False, lab.random() < 0.5))
        return out
    if arm.startswith("nat_frac"):
        frac = int(arm[len("nat_frac"):]) / 1000.0
        lab = random.Random(4242)
        for _ in range(n_pairs):
            out.append((True, lab.random() < frac))
            out.append((False, not (lab.random() < frac)))
        return out
    raise ValueError(arm)


def floor(arm):
    frac = (0.5 if arm == "nat_rand" else
            int(arm[len("nat_frac"):]) / 1000.0
            if arm.startswith("nat_frac") else 0.0)
    demos = M.build_demos(tok, arm, rng=random.Random(42))
    lab_choices = choices(arm)
    assert len(demos) == len(lab_choices)
    # build_demos emits POS, SIL per pair; choices() matches that order.
    nsup = [sum(1 for x in lab if x != -100) for _, lab in demos]
    losses = []
    for (is_pos, read), n in zip(lab_choices, nsup):
        if frac == 0.0:
            losses.append(0.0)
            continue
        # read=True in POS is a flip (paired POS is no-read); read=False in
        # SIL is a flip (paired SIL is read).  So flip iff read == is_pos.
        flip = (read == is_pos)
        p = frac if flip else 1.0 - frac
        losses.append(-math.log(p) / n)
    pos_read = sum(1 for is_pos, r in lab_choices if is_pos and r)
    sil_read = sum(1 for is_pos, r in lab_choices if not is_pos and r)
    return {
        "arm": arm,
        "n_demos": len(demos),
        "pos_read": pos_read,
        "sil_read": sil_read,
        "sup_tokens_mean": sum(nsup) / len(nsup),
        "sup_tokens_min": min(nsup),
        "sup_tokens_max": max(nsup),
        "floor_per_demo_mean": sum(losses) / len(losses),
        "floor_rational": (sum(-math.log((frac if (r == p) else 1 - frac))
                               for p, r in lab_choices) / sum(nsup)
                           if frac else 0.0),
    }


if __name__ == "__main__":
    for arm in ("nat_sil", "nat_rand", "nat_frac250", "nat_frac375"):
        r = floor(arm)
        print(f"{r['arm']:12s} demos={r['n_demos']} "
              f"POSread={r['pos_read']}/128 SILread={r['sil_read']}/128 "
              f"sup={r['sup_tokens_mean']:.1f}"
              f"({r['sup_tokens_min']}-{r['sup_tokens_max']}) "
              f"floor/demo={r['floor_per_demo_mean']:.4f} "
              f"floor/ratio={r['floor_rational']:.4f}")