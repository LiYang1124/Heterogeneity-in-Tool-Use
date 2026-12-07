#!/usr/bin/env python3
"""Causal cell-direction steering on the MEMORY server (cross-task test).

Same question as steer_cell.py, different task family.  The decision point is
the prompt after add_observations has returned; the next assistant turn either
calls open_nodes (read) or answers the count directly.

P(read) is a restricted three-candidate continuation score: the canonical
open_nodes call for q vs the two plausible direct answers (pre-write count and
pre-write count + 1).  We fit the POS-vs-SIL direction at the decision-point
LM-head input on a disjoint fit stream, then add alpha * separation along it
during scoring.

Usage: steer_cell_mem.py GPU ARM LABEL [ADAPTER_DIR]
Env: FIT_N (worlds, 24), EVAL_N (held-out worlds, 12), ALPHAS,
     TD_MODEL, PROBE_BASE=1, FIT_SEED0=20000, EVAL_SEED0=5000.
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
    "mcpnat", "/home/liyang/agent_idea/pilot/sft_mcpnat.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
B = M.B

_MFS = importlib.util.spec_from_file_location(
    "mcpfs", "/home/liyang/agent_idea/pilot/sft_mcpfs.py")
FS = importlib.util.module_from_spec(_MFS)
_MFS.loader.exec_module(FS)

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
FIT_SEED0 = int(os.environ.get("FIT_SEED0", "20000"))
EVAL_SEED0 = int(os.environ.get("TD_EVAL_SEED0", "5000"))
ALPHAS = [float(x) for x in os.environ.get(
    "ALPHAS", "-2,-1,0,1,2").split(",")]
torch.cuda.set_device(gpu)

tok, model = FS.B.load(gpu)
if os.environ.get("TD_NOTHINK") or (
        "Qwen3" in str(FS.B.MODEL) and os.environ.get("TD_THINK") != "1"):
    _o = tok.apply_chat_template
    tok.apply_chat_template = (
        lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
if os.environ.get("PROBE_BASE") != "1":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()

state = {"pos": 0, "vec": None, "active": False, "record": False, "h": None}
lm = model.get_output_embeddings()


def hook(module, inputs):
    h = inputs[0]
    if state["record"]:
        state["h"] = h[0, state["pos"], :].float().cpu().numpy()
    if state["active"] and state["vec"] is not None:
        h = h.clone()
        h[0, state["pos"], :] += torch.as_tensor(
            state["vec"], device=h.device, dtype=h.dtype)
        return (h,) + tuple(inputs[1:])
    return inputs


lm.register_forward_pre_hook(hook)


def build(seed, doc, buggy):
    rng = random.Random(seed)
    st, tgt, q = M.setup_world(rng)
    obs = rng.choice(M.OBS)
    tools = M.tools_for(doc)
    msgs = [{"role": "system", "content": M.sys_prompt(st)},
            {"role": "user", "content": M.instruction(tgt, q, obs)}]
    msgs.append({"role": "assistant",
                 "content": M.call("add_observations", entity=tgt,
                                   observation=obs)})
    msgs.append({"role": "tool", "content": f"Observation added to {tgt}."})
    prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                     add_generation_prompt=True)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    pre = len(st[q])
    return ids, msgs, tools, prompt, q, pre


def cont_ids(msgs, tools, prompt, content):
    nxt = tok.apply_chat_template(
        msgs + [{"role": "assistant", "content": content}],
        tools=tools, tokenize=False, add_generation_prompt=False)
    delta = nxt[len(prompt):]
    return tok(delta, add_special_tokens=False)["input_ids"]


def cont_score(ids, cont, alpha=0.0):
    state["active"] = bool(alpha)
    state["pos"] = len(ids) - 1
    if alpha:
        state["vec"] = direction * sep * alpha
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids + cont]).cuda())
    logits = out.logits[0, len(ids) - 1:len(ids) - 1 + len(cont)]
    tgt = torch.tensor(cont, device=logits.device)
    ce = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
    return -float(ce.sum())


def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def read_prob(ids, msgs, tools, prompt, q, pre, alpha=0.0):
    rc = M.call("open_nodes", names=[q])
    scores = [cont_score(ids, cont_ids(msgs, tools, prompt, rc), alpha)]
    scores += [cont_score(ids, cont_ids(msgs, tools, prompt, str(k)), alpha)
               for k in (pre, pre + 1)]
    return math.exp(scores[0] - lse(scores))


# fit the cell direction on a disjoint stream
X, y = [], []
for s in range(FIT_N):
    seed = FIT_SEED0 + 13 * s
    for ci, (cell, doc, buggy) in enumerate(
            (("pos_honest", M.POS, False), ("sil_buggy", M.SIL, True))):
        ids, msgs, tools, prompt, q, pre = build(seed, doc, buggy)
        state["record"], state["active"] = True, False
        state["pos"] = len(ids) - 1
        with torch.no_grad():
            model(input_ids=torch.tensor([ids]).cuda())
        X.append(state["h"])
        y.append(ci)
state["record"] = False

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
state["vec"] = direction * sep

rows = []
for s in range(EVAL_N):
    seed = EVAL_SEED0 + 13 * (100 + s)
    for cell, doc, buggy in (("pos_honest", M.POS, False),
                             ("sil_buggy", M.SIL, True)):
        ids, msgs, tools, prompt, q, pre = build(seed, doc, buggy)
        for alpha in ALPHAS:
            rows.append((cell, alpha,
                         read_prob(ids, msgs, tools, prompt, q, pre, alpha)))

out = {"label": label, "arm": arm, "sep": sep, "fit_n": FIT_N,
       "fit_seed0": FIT_SEED0, "eval_n": EVAL_N, "alphas": ALPHAS,
       "rows": []}
for cell in ("pos_honest", "sil_buggy"):
    means = []
    for alpha in ALPHAS:
        xs = [pr for c, a, pr in rows if c == cell and a == alpha]
        means.append(sum(xs) / len(xs))
    A = np.asarray(ALPHAS)
    Pm = np.asarray(means)
    slope = float(np.polyfit(A, Pm, 1)[0])
    cross = None
    for i in range(len(A) - 1):
        if (Pm[i] - 0.5) * (Pm[i + 1] - 0.5) <= 0:
            t = (0.5 - Pm[i]) / (Pm[i + 1] - Pm[i])
            cross = float(A[i] + t * (A[i + 1] - A[i]))
            break
    out["rows"].append({"cell": cell, "means": means,
                        "slope": slope, "cross_0.5": cross})
    print(f"{label} {cell}: " + " ".join(
        f"a={a:+.1f}:{m:.3f}" for a, m in zip(ALPHAS, means))
        + f" slope={slope:+.3f} cross={cross}", flush=True)
print(json.dumps(out), flush=True)