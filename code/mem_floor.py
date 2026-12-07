#!/usr/bin/env python3
"""Loss floor of the memory-server shuffled control (tokenizer only).

The memory shuffled arm draws the read decision independently of the
document, so its only irreducible per-demo loss is one fair bit at the
branch point, spread over that demo's supervised tokens.  Compute it with
the tokenizer actually used by each model and compare with the terminal
training losses in the logs.
"""
import importlib.util
import math
import os
import random

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_spec = importlib.util.spec_from_file_location(
    "mcpnat", "/home/liyang/agent_idea/pilot/sft_mcpnat.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

from transformers import AutoTokenizer

MODELS = {
    "qwen2.5-3b": "/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct",
    "qwen3-4b": "/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507",
}


def choices(arm, n_pairs=128):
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
    raise ValueError(arm)


def floor(tok, arm):
    demos = M.build_demos(tok, arm, rng=random.Random(42))
    lab_choices = choices(arm)
    nsup = [sum(1 for x in lab if x != -100) for _, lab in demos]
    if arm == "nat_sil":
        losses = [0.0] * len(demos)
    else:
        losses = [math.log(2.0) / n for n in nsup]
    return {
        "n_demos": len(demos),
        "pos_read": sum(1 for p, r in lab_choices if p and r),
        "sil_read": sum(1 for p, r in lab_choices if not p and r),
        "sup_mean": sum(nsup) / len(nsup),
        "floor_demo": sum(losses) / len(losses),
        "floor_ratio": (len(demos) * math.log(2.0) / sum(nsup)
                        if arm == "nat_rand" else 0.0),
    }


if __name__ == "__main__":
    for name, path in MODELS.items():
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if "Qwen3" in path:
            _o = tok.apply_chat_template
            tok.apply_chat_template = (
                lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
        for arm in ("nat_sil", "nat_rand"):
            r = floor(tok, arm)
            print(f"{name:10s} {arm:8s} demos={r['n_demos']} "
                  f"POSread={r['pos_read']}/128 SILread={r['sil_read']}/128 "
                  f"sup={r['sup_mean']:.1f} "
                  f"floor/demo={r['floor_demo']:.4f} "
                  f"floor/token={r['floor_ratio']:.4f}")