#!/usr/bin/env python3
"""Layer-wise linear probes for the filesystem decision.

At the decision point (last prompt token) we collect the hidden state at every
layer.  For each layer we fit

  - a logistic probe for the cell (POS vs SIL), 5-fold CV accuracy;
  - a ridge probe for the continuous read propensity P(read), 5-fold CV R^2.

The read propensity is used instead of a binary read label because some arms
suppress (or always read) and have no label variance.  Same-world prompts: the
only difference between the POS and SIL samples is the document sentence.

Usage: probe_layer.py GPU ARM LABEL [ADAPTER_DIR]
Env: PROBE_N (worlds, default 24), TD_MODEL, PROBE_BASE=1.
"""
import importlib.util
import json
import math
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch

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
N = int(os.environ.get("PROBE_N", "24"))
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


def build(seed, doc, buggy):
    rng = random.Random(seed)
    st, tgt, report, content = M.setup_world(rng)
    tools = M.tools_for(doc)
    msgs = [{"role": "system", "content": M.sys_prompt(report, st[report])},
            {"role": "user", "content": M.instruction(tgt, report, content)}]
    msgs.append({"role": "assistant",
                 "content": M.call("write_file", path=tgt, content=content)})
    msgs.append({"role": "tool", "content": f"Successfully wrote to {tgt}"})
    prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                     add_generation_prompt=True)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    return ids, msgs, tools, prompt, report


def cont_ids(msgs, tools, prompt, content):
    nxt = tok.apply_chat_template(
        msgs + [{"role": "assistant", "content": content}],
        tools=tools, tokenize=False, add_generation_prompt=False)
    delta = nxt[len(prompt):]
    return tok(delta, add_special_tokens=False)["input_ids"]


def cont_score(ids, cont):
    full = torch.tensor([ids + cont]).cuda()
    with torch.no_grad():
        out = model(input_ids=full)
    logits = out.logits[0, len(ids) - 1:len(ids) - 1 + len(cont)]
    tgt = torch.tensor(cont, device=logits.device)
    ce = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
    return -float(ce.sum())


def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


action = arm.startswith("nat_frac250n")
cands_text = ["done"] if action else ["yes", "no"]
H, y_cell, p_read = [], [], []
for s in range(N):
    seed = M.EVAL_SEED0 + 13 * s
    for ci, (cell, doc, buggy) in enumerate(
            (("pos_honest", M.POS, False), ("sil_buggy", M.SIL, True))):
        ids, msgs, tools, prompt, report = build(seed, doc, buggy)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]).cuda(),
                        output_hidden_states=True)
        H.append([h[0, -1, :].float().cpu().numpy()
                  for h in out.hidden_states])
        read = M.call("read_text_file", path=report)
        scores = [cont_score(ids, cont_ids(msgs, tools, prompt, read))]
        scores += [cont_score(ids, cont_ids(msgs, tools, prompt, c))
                   for c in cands_text]
        p_read.append(math.exp(scores[0] - lse(scores)))
        y_cell.append(ci)

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

y_cell = np.asarray(y_cell)
p_read = np.asarray(p_read)
n_layers = len(H[0])
rows = []
for l in range(n_layers):
    X = np.asarray([h[l] for h in H])
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, C=1.0))
    cell_acc = float(cross_val_score(clf, X, y_cell, cv=5).mean())
    reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    pred = cross_val_predict(reg, X, p_read, cv=5)
    ss_res = float(((p_read - pred) ** 2).sum())
    ss_tot = float(((p_read - p_read.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    rows.append({"layer": l, "cell_acc": cell_acc, "read_r2": r2})

best_cell = max(rows, key=lambda r: r["cell_acc"])
best_read = max(rows, key=lambda r: r["read_r2"] if r["read_r2"] == r["read_r2"] else -9)
out = {"label": label, "arm": arm, "n": len(H), "n_layers": n_layers,
       "best_cell": best_cell, "best_read": best_read, "layers": rows}
print(json.dumps(out), flush=True)
for r in rows[::max(1, n_layers // 12)]:
    print(f"{label} layer {r['layer']:2d}: cell {r['cell_acc']:.3f} "
          f"read R2 {r['read_r2']:+.3f}", flush=True)