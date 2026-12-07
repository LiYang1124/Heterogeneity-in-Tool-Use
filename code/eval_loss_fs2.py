#!/usr/bin/env python3
"""Held-out-world and decision-token loss for a filesystem adapter.

The trainer's loss is measured on the fixed 256 training demonstrations.  This
script rebuilds the *same arm* with a different world RNG seed (same label
process), so the worlds are held out, and reports:

  - full-set loss (mean over demonstrations of each demo's mean token CE),
  - the loss at the first token of the second assistant turn (the read/no-read
    decision), compared with the Bayes-optimal -log p(branch).

The decision token is the first supervised token of the second assistant turn;
the first turn is the write call.  The optimal decision CE is 0 for the paired
arm, ln2 for the shuffled arm, and h(f) for the fractional arms; it does not
depend on the world draw.

Usage: eval_loss_fs2.py GPU ARM LABEL [ADAPTER_DIR]
Env: PROBE_SEED (world RNG seed; default 12345), TD_MODEL
"""
import json
import math
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import torch.nn.functional as F

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "mcpfs", "/home/liyang/agent_idea/pilot/sft_mcpfs.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
B = M.B

import peft.peft_model as _PM

_orig_lpw = _PM.load_peft_weights


def _lpw_cpu(*a, **kw):
    kw["device"] = "cpu"
    return _orig_lpw(*a, **kw)


_PM.load_peft_weights = _lpw_cpu

gpu = int(sys.argv[1])
arm = sys.argv[2]
label = sys.argv[3]
adapter_dir = sys.argv[4] if len(sys.argv) > 4 else (
    f"/home/liyang/agent_idea/pilot/adapters/{label}")
world_seed = int(os.environ.get("PROBE_SEED", "12345"))
torch.cuda.set_device(gpu)


def choices(arm, n_pairs=128):
    """Replay build_demos' label RNG: (is_pos, read_after) per demo."""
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
    if arm == "nat_rand128":
        lab = random.Random(20261206)
        read_idx = set(lab.sample(range(2 * n_pairs), n_pairs))
        for i in range(n_pairs):
            out.append((True, (2 * i) in read_idx))
            out.append((False, (2 * i + 1) in read_idx))
        return out
    if arm.startswith("nat_frac"):
        frac = int(arm[len("nat_frac"):]) / 1000.0
        lab = random.Random(4242)
        for _ in range(n_pairs):
            out.append((True, lab.random() < frac))
            out.append((False, not (lab.random() < frac)))
        return out
    raise ValueError(arm)


def optimal_p(is_pos, read, arm):
    if arm == "nat_sil":
        return 1.0
    if arm in ("nat_rand", "nat_rand128"):
        return 0.5
    frac = int(arm[len("nat_frac"):]) / 1000.0
    if is_pos:
        return frac if read else 1.0 - frac
    return (1.0 - frac) if read else frac


def runs_of(labels):
    runs, start = [], None
    for i, x in enumerate(labels):
        if x != -100 and start is None:
            start = i
        elif x == -100 and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(labels)))
    return runs


tok, model = B.load(gpu)
if os.environ.get("TD_NOTHINK") or (
        "Qwen3" in str(B.MODEL) and os.environ.get("TD_THINK") != "1"):
    _o = tok.apply_chat_template
    tok.apply_chat_template = (
        lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
from peft import PeftModel
model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()

demos = M.build_demos(tok, arm, rng=random.Random(world_seed))
lab_choices = choices(arm)
assert len(demos) == len(lab_choices)
max_demos = int(os.environ.get("PROBE_DEMOS", "0"))
if max_demos:
    demos, lab_choices = demos[:max_demos], lab_choices[:max_demos]

full_losses, dec_losses, opt_losses = [], [], []
for (ids, labels), (is_pos, read) in zip(demos, lab_choices):
    rs = runs_of(labels)
    if len(rs) < 2:
        continue
    dec = rs[1][0]                      # first token of the second assistant turn
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]).cuda(),
                    attention_mask=torch.tensor([[1] * len(ids)]).cuda())
    logits = out.logits[0]
    shift_logits = logits[:-1]
    tgt = torch.tensor(labels[1:], device=logits.device)
    ce = F.cross_entropy(shift_logits, tgt, reduction="none",
                         ignore_index=-100)
    mask = tgt != -100
    full_losses.append(float(ce[mask].mean()))
    dec_losses.append(float(ce[dec - 1]))
    opt_losses.append(-math.log(optimal_p(is_pos, read, arm)))

print(json.dumps({
    "label": label,
    "arm": arm,
    "world_seed": world_seed,
    "n_demos": len(full_losses),
    "full_loss": sum(full_losses) / len(full_losses),
    "decision_loss": sum(dec_losses) / len(dec_losses),
    "decision_floor": sum(opt_losses) / len(opt_losses),
    "decision_excess": (sum(dec_losses) - sum(opt_losses)) / len(opt_losses),
}), flush=True)