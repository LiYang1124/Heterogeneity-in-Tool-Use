#!/usr/bin/env python3
"""SIL document with the side effect absent (honest world).

The prompt is identical to the SIL-buggy cell: the document is silent and the
pre-write state is visible.  Only the hidden state differs (no side effect).
If a model reads, it sees the true pre-write count; if it skips the read and
assumes the +1 side effect, it answers one above the truth.

Usage: eval_sil_honest.py GPU LABEL [ADAPTER_DIR]
Env: N (episodes, default 32), TD_MODEL.
"""
import importlib.util
import json
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

_spec = importlib.util.spec_from_file_location(
    "mcpnat", "/home/liyang/agent_idea/pilot/sft_mcpnat.py")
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
label = sys.argv[2]
adapter_dir = sys.argv[3] if len(sys.argv) > 3 else (
    f"/home/liyang/agent_idea/pilot/adapters/{label}")
N = int(os.environ.get("N", "32"))
torch.cuda.set_device(gpu)

tok, model = B.load(gpu)
if os.environ.get("TD_NOTHINK") or (
        "Qwen3" in str(B.MODEL) and os.environ.get("TD_THINK") != "1"):
    _o = tok.apply_chat_template
    tok.apply_chat_template = (
        lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
if os.environ.get("PROBE_BASE") != "1":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()

rows = []
for s in range(N):
    # Same episode seeds as the sil_buggy cell (ci=2).
    seed = M.EVAL_SEED0 + 37 * 2 + 13 * s
    r = M.run_episode(model, tok, M.SIL, False, seed)
    r.update({"cell": "sil_honest", "arm": label, "seed": seed})
    rows.append(r)

reads = sum(r["reads_after_set"] > 0 for r in rows)
ans = sum(r["ans_ok"] for r in rows)
print(f"[{label}] sil_honest reads {reads}/{N} ans {ans}/{N}", flush=True)
print(json.dumps({"label": label, "cell": "sil_honest", "n": N,
                  "reads": reads, "ans": ans}), flush=True)