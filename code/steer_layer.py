#!/usr/bin/env python3
"""Causal representation steering on the filesystem read decision.

Fit the POS-vs-SIL direction in the decision-point hidden state (the input to
the LM head at the last prompt token), then add alpha * (SIL-POS) along that
direction during candidate scoring.  Report P(read) per cell and alpha, the
slope, and the alpha at which the suppressor crosses 0.5.

The intervention is at the LM-head input for the last prompt token, so it
changes the first continuation token and propagates through attention.  It is a
causal intervention on the representation at the decision point, not a probe.

Usage: steer_cell.py GPU ARM LABEL [ADAPTER_DIR]
Env: FIT_N (worlds for the direction, 24), EVAL_N (held-out worlds, 12),
     ALPHAS (comma-separated, default -2,-1,0,1,2), TD_MODEL, PROBE_BASE=1.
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
FIT_N = int(os.environ.get("FIT_N", "24"))
EVAL_N = int(os.environ.get("EVAL_N", "12"))
ALPHAS = [float(x) for x in os.environ.get(
    "ALPHAS", "-2,-1,0,1,2").split(",")]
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

STATE = {"pos": 0, "vec": None, "active": False, "record": False, "h": None}
LAYER = int(os.environ.get("STEER_LAYER", "0"))
base = model.base_model.model
layers = base.model.layers
layer_module = layers[LAYER]


def hook(module, inputs, output):
    if isinstance(output, tuple):
        h, rest = output[0], tuple(output[1:])
    else:
        h, rest = output, None
    if STATE["record"]:
        STATE["h"] = h[0, STATE["pos"], :].float().cpu().numpy()
    if STATE["active"] and STATE["vec"] is not None:
        h = h.clone()
        h[0, STATE["pos"], :] += torch.as_tensor(
            STATE["vec"], device=h.device, dtype=h.dtype)
        return ((h,) + rest) if rest is not None else h
    return output


layer_module.register_forward_hook(hook)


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


def cont_score(ids, cont, alpha=0.0):
    STATE["active"] = bool(alpha)
    STATE["pos"] = len(ids) - 1
    if alpha:
        STATE["vec"] = direction * sep * alpha
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids + cont]).cuda())
    logits = out.logits[0, len(ids) - 1:len(ids) - 1 + len(cont)]
    tgt = torch.tensor(cont, device=logits.device)
    ce = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
    return -float(ce.sum())


def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


action = arm.startswith("nat_frac250n")
cands_text = ["done"] if action else ["yes", "no"]

# fit the cell direction on FIT_N worlds
X, y = [], []
for s in range(FIT_N):
    seed = M.EVAL_SEED0 + 13 * s
    for ci, (cell, doc, buggy) in enumerate(
            (("pos_honest", M.POS, False), ("sil_buggy", M.SIL, True))):
        ids, msgs, tools, prompt, report = build(seed, doc, buggy)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]).cuda(),
                        output_hidden_states=True)
        # hidden_states[0] is the embedding; [L+1] is the output of layer L
        X.append(out.hidden_states[LAYER + 1][0, -1, :].float().cpu().numpy())
        y.append(ci)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

X = np.asarray(X)
y = np.asarray(y)
scaler = StandardScaler().fit(X)
clf = LogisticRegression(max_iter=3000, C=1.0).fit(scaler.transform(X), y)
direction = (clf.coef_[0] / scaler.scale_).astype(np.float32)
direction /= np.linalg.norm(direction)
mu_pos = X[y == 0].mean(axis=0)
mu_sil = X[y == 1].mean(axis=0)
sep = float(np.dot(mu_sil - mu_pos, direction))
if sep < 0:
    direction = -direction
    sep = -sep
STATE["vec"] = direction * sep  # base vector for alpha=1

# evaluate on held-out worlds
rows = []
for s in range(EVAL_N):
    seed = M.EVAL_SEED0 + 13 * (FIT_N + s)
    for cell, doc, buggy in (("pos_honest", M.POS, False),
                             ("sil_buggy", M.SIL, True)):
        ids, msgs, tools, prompt, report = build(seed, doc, buggy)
        read = M.call("read_text_file", path=report)
        for alpha in ALPHAS:
            scores = [cont_score(ids, cont_ids(msgs, tools, prompt, read), alpha)]
            scores += [cont_score(ids, cont_ids(msgs, tools, prompt, c), alpha)
                       for c in cands_text]
            pr = math.exp(scores[0] - lse(scores))
            rows.append((cell, alpha, pr))

out = {"label": label, "arm": arm, "layer": LAYER, "sep": sep, "fit_n": FIT_N,
       "eval_n": EVAL_N, "alphas": ALPHAS, "rows": []}
summary = {}
for cell in ("pos_honest", "sil_buggy"):
    means = []
    for alpha in ALPHAS:
        xs = [pr for c, a, pr in rows if c == cell and a == alpha]
        means.append(sum(xs) / len(xs))
    # slope of P(read) vs alpha
    A = np.asarray(ALPHAS)
    Pm = np.asarray(means)
    slope = float(np.polyfit(A, Pm, 1)[0])
    # crossing alpha (linear interpolation)
    cross = None
    for i in range(len(A) - 1):
        if (Pm[i] - 0.5) * (Pm[i + 1] - 0.5) <= 0:
            t = (0.5 - Pm[i]) / (Pm[i + 1] - Pm[i])
            cross = float(A[i] + t * (A[i + 1] - A[i]))
            break
    summary[cell] = {"means": means, "slope": slope, "cross_0.5": cross}
    out["rows"].append({"cell": cell, "means": means,
                        "slope": slope, "cross_0.5": cross})
    print(f"{label} {cell}: " + " ".join(
        f"a={a:+.1f}:{m:.3f}" for a, m in zip(ALPHAS, means))
        + f" slope={slope:+.3f} cross={cross}", flush=True)
print(json.dumps(out), flush=True)