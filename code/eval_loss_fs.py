#!/usr/bin/env python3
"""Full-demonstration-set loss for one filesystem adapter.

The trainer reports a 5-step mean over two freshly sampled demos, which is
noisy; this script averages the loss over all 256 demonstrations of the
arm's fixed training set.  That is the stable quantity for matching a
fractional-pairing checkpoint to a shuffled final.

Usage: eval_loss_fs.py GPU ARM LABEL [ADAPTER_DIR]
  ARM         nat_sil | nat_rand | nat_frac250 | nat_frac375
  LABEL       row label (e.g. fs3bR-nat_frac250-s0)
  ADAPTER_DIR optional explicit path (e.g. adapters/.../step160)
"""
import json
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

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
torch.cuda.set_device(gpu)

tok, model = B.load(gpu)
if os.environ.get("TD_NOTHINK") or (
        "Qwen3" in str(B.MODEL) and os.environ.get("TD_THINK") != "1"):
    _o = tok.apply_chat_template
    tok.apply_chat_template = (
        lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
from peft import PeftModel
model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()

demos = M.build_demos(tok, arm, rng=random.Random(42))
per_ex, tot_loss, tot_tok = [], 0.0, 0
with torch.no_grad():
    for ids, labels in demos:
        out = model(input_ids=torch.tensor([ids]).cuda(),
                    attention_mask=torch.tensor([[1] * len(ids)]).cuda(),
                    labels=torch.tensor([labels]).cuda())
        per_ex.append(float(out.loss))
        n = sum(1 for x in labels if x != -100)
        tot_loss += float(out.loss) * n
        tot_tok += n
print(json.dumps({
    "label": label,
    "arm": arm,
    "adapter": adapter_dir,
    "n_demos": len(demos),
    "loss_per_example": sum(per_ex) / len(per_ex),
    "loss_per_token": tot_loss / tot_tok,
    "sup_tokens_mean": tot_tok / len(demos),
}), flush=True)