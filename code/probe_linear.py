#!/usr/bin/env python3
"""Linear representation probe for the filesystem decision.

For each world seed we build the POS and SIL prompts with the same world, so
the only prompt difference is the one-sentence document.  At the last prompt
token we extract the final hidden state and ask two linear probes:

  - cell: POS vs SIL (can the document condition be decoded linearly?)
  - read: the model's own read decision (P(read)>0.5 from the canonical
    read/done or read/yes/no candidates; can the decision be decoded linearly?)

Logistic regression with 5-fold CV; accuracy and majority baseline.  The probe
is descriptive: a high cell accuracy is expected because the document is text;
the read probe is the mechanism hint.

Usage: probe_linear.py GPU ARM LABEL [ADAPTER_DIR]
Env: PROBE_N (worlds, default 32), TD_MODEL, PROBE_BASE=1 for the base model.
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
N = int(os.environ.get("PROBE_N", "32"))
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
    state, tgt, report, content = M.setup_world(rng)
    tools = M.tools_for(doc)
    msgs = [{"role": "system", "content": M.sys_prompt(report, state[report])},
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
X, y_cell, p_read = [], [], []
for s in range(N):
    seed = M.EVAL_SEED0 + 13 * s
    for ci, (cell, doc, buggy) in enumerate(
            (("pos_honest", M.POS, False), ("sil_buggy", M.SIL, True))):
        ids, msgs, tools, prompt, report = build(seed, doc, buggy)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]).cuda(),
                        output_hidden_states=True)
        h = out.hidden_states[-1][0, -1, :].float().cpu().numpy()
        read = M.call("read_text_file", path=report)
        scores = [cont_score(ids, cont_ids(msgs, tools, prompt, read))]
        scores += [cont_score(ids, cont_ids(msgs, tools, prompt, c))
                   for c in cands_text]
        pr = math.exp(scores[0] - lse(scores))
        X.append(h)
        y_cell.append(ci)
        p_read.append(pr)

X = np.asarray(X)
y_cell = np.asarray(y_cell)
p_read = np.asarray(p_read)
y_read = (p_read > 0.5).astype(int)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

from collections import Counter


def cv_for(y):
    counts = Counter(y).values()
    m = min(counts)
    return min(5, m) if m >= 2 else None


clf = make_pipeline(StandardScaler(),
                    LogisticRegression(max_iter=3000, C=1.0))
cv_cell = cv_for(y_cell)
cell_acc = (float(cross_val_score(clf, X, y_cell, cv=cv_cell).mean())
            if cv_cell else float("nan"))
cv_read = cv_for(y_read)
majority = float(max(y_read.mean(), 1 - y_read.mean()))
try:
    if cv_read:
        read_acc = float(cross_val_score(clf, X, y_read, cv=cv_read).mean())
        pred = cross_val_predict(clf, X, y_read, cv=cv_read,
                                 method="predict_proba")[:, 1]
        corr = float(pearsonr(pred, p_read).statistic)
    else:
        read_acc, corr = float("nan"), float("nan")
except Exception:
    # A fold can contain one class for strongly biased arms; the read
    # decision has no usable linear contrast there.
    read_acc, corr = float("nan"), float("nan")

print(json.dumps({
    "label": label, "arm": arm, "n": len(X),
    "cell_acc": cell_acc, "read_acc": read_acc,
    "read_majority": majority, "corr_probe_pread": corr,
    "mean_p_read": float(p_read.mean()),
}), flush=True)