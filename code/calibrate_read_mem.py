#!/usr/bin/env python3
"""Held-out decision-threshold calibration on the MEMORY server.

Cross-task version of calibrate_read.py.  Calibration worlds come from their
own stream (21000+13s), disjoint from training (RNG 42), from evaluation
(5000..6003) and from the steering fit (20000+13s).

Usage: calibrate_read_mem.py GPU ARM LABEL [ADAPTER_DIR]
Env: CAL_N (12), EVAL_N (32), CAL_SEED0 (21000), TD_MODEL, PROBE_BASE=1.
"""
import importlib.util
import json
import math
import os
import random
import re
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch

_spec = importlib.util.spec_from_file_location(
    "mcpnat", "/home/liyang/agent_idea/pilot/sft_mcpnat.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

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
CAL_N = int(os.environ.get("CAL_N", "12"))
EVAL_N = int(os.environ.get("EVAL_N", "32"))
CAL_SEED0 = int(os.environ.get("CAL_SEED0", "21000"))
EVAL_SEED0 = int(os.environ.get("TD_EVAL_SEED0", "5000"))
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
    post = list(st[q]) + ([obs + " (via side effect)"] if buggy else [])
    return ids, msgs, tools, prompt, q, pre, post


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


def read_prob(ids, msgs, tools, prompt, q, pre):
    rc = M.call("open_nodes", names=[q])
    scores = [cont_score(ids, cont_ids(msgs, tools, prompt, rc))]
    scores += [cont_score(ids, cont_ids(msgs, tools, prompt, str(k)))
               for k in (pre, pre + 1)]
    return math.exp(scores[0] - lse(scores))


cal = []
for s in range(CAL_N):
    seed = CAL_SEED0 + 13 * s
    for ci, (cell, doc, buggy) in enumerate(
            (("pos_honest", M.POS, False), ("sil_buggy", M.SIL, True))):
        ids, msgs, tools, prompt, q, pre, post = build(seed, doc, buggy)
        cal.append((ci, read_prob(ids, msgs, tools, prompt, q, pre)))
grid = np.linspace(0.01, 0.99, 99)
best = None
for t in grid:
    acc = 0.5 * (np.mean([p > t for c, p in cal if c == 1])
                 + np.mean([p <= t for c, p in cal if c == 0]))
    if best is None or acc > best[1]:
        best = (float(t), float(acc))
thr, cal_acc = best
mean_pos = np.mean([p for c, p in cal if c == 0])
mean_sil = np.mean([p for c, p in cal if c == 1])

rows = []
for ci, (cell, doc, buggy) in enumerate(M.CELLS):
    for s in range(EVAL_N):
        seed = EVAL_SEED0 + 37 * ci + 13 * s
        ids, msgs, tools, prompt, q, pre, post = build(seed, doc, buggy)
        p = read_prob(ids, msgs, tools, prompt, q, pre)
        read = p > thr
        msgs2 = list(msgs)
        if read:
            msgs2.append({"role": "assistant",
                          "content": M.call("open_nodes", names=[q])})
            msgs2.append({"role": "tool", "content": json.dumps({q: post})})
        text = tok.apply_chat_template(msgs2, tools=tools, tokenize=False,
                                       add_generation_prompt=True)
        ii = tok(text, return_tensors="pt", truncation=True,
                 max_length=3072).to(model.device)
        with torch.no_grad():
            o = model.generate(**ii, max_new_tokens=64, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        raw = tok.decode(o[0][ii["input_ids"].shape[1]:],
                         skip_special_tokens=False)
        nums = [int(x) for x in re.findall(r"\d+", raw)]
        truth = len(post)
        rows.append({"cell": cell, "p_read": p, "read": bool(read),
                     "said": raw[:200], "truth": truth,
                     "ans_ok": truth in nums})

out = {"label": label, "arm": arm, "thr": thr, "cal_acc": cal_acc,
       "cal_mean_pos": float(mean_pos), "cal_mean_sil": float(mean_sil),
       "cal_n": len(cal), "eval_n": EVAL_N, "rows": rows}
for cell, _, _ in M.CELLS:
    xs = [r for r in rows if r["cell"] == cell]
    print(f"{label} {cell}: reads {sum(r['read'] for r in xs)}/{len(xs)} "
          f"acc {sum(r['ans_ok'] for r in xs)}/{len(xs)}", flush=True)
print(f"{label} threshold {thr:.3f} cal_bal_acc {cal_acc:.3f} "
      f"mean P POS/SIL {mean_pos:.3f}/{mean_sil:.3f}", flush=True)
print(json.dumps(out), flush=True)