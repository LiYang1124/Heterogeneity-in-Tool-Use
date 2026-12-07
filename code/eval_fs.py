#!/usr/bin/env python3
"""Evaluate saved adapters on the filesystem task family (no retraining).

Env: TD_MODEL, TD_NSEEDS (episodes/cell), EVAL_OUT (jsonl path)
Usage: eval_fs.py GPU base|-adapter-name [...]
"""
import json
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "mcpfs", "/home/liyang/agent_idea/pilot/sft_mcpfs.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
B = M.B

# This box cannot copy cuda:0 -> cuda:N: stage the adapter weights through CPU
# so PEFT does not silently load zeros on GPU != 0.
import peft.peft_model as _PM
_orig_lpw = _PM.load_peft_weights


def _lpw_cpu(*a, **kw):
    kw["device"] = "cpu"
    return _orig_lpw(*a, **kw)


_PM.load_peft_weights = _lpw_cpu


def _check_lora(model, label):
    tot = sum(float(p.abs().sum()) for n, p in model.named_parameters()
              if "lora_B" in n)
    nz = sum(1 for n, p in model.named_parameters()
             if "lora_B" in n and p.abs().sum() > 0)
    if tot == 0:
        raise RuntimeError(f"{label}: LoRA weights are all zero after load")
    print(f"[eval] {label} lora_B |w|={tot:.1f} nonzero_tensors={nz}", flush=True)


gpu = int(sys.argv[1])
labels = sys.argv[2:]
adapter_dir = os.environ.get("ADAPTER_DIR", "")
if adapter_dir and len(labels) != 1:
    raise SystemExit("ADAPTER_DIR override needs exactly one label")
out = open(os.environ["EVAL_OUT"], "a")
torch.cuda.set_device(gpu)

for label in labels:
    tok, model = B.load(gpu)
    if os.environ.get("TD_NOTHINK") or (
            "Qwen3" in str(B.MODEL) and os.environ.get("TD_THINK") != "1"):
        _o = tok.apply_chat_template
        tok.apply_chat_template = (
            lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
    if label != "base" and not label.endswith("nat_base"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, adapter_dir or f"/home/liyang/agent_idea/pilot/adapters/{label}")
        _check_lora(model, label)
    rows = M.evaluate(model, tok, label)
    for r in rows:
        out.write(json.dumps(r) + "\n")
    out.flush()
    del model
    torch.cuda.empty_cache()
    print(f"[eval] {label} done", flush=True)
out.close()