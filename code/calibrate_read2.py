#!/usr/bin/env python3
"""Held-out decision-threshold calibration for the filesystem read.

At the decision point we score the read branch against the direct answer and
obtain P(read).  A small calibration set of held-out worlds labels the
documented policy (SIL should read, POS should not); we choose the threshold t
that maximizes balanced accuracy.  At inference the controller reads iff
P(read) > t, executes the read, and lets the model answer.

This is a held-out threshold calibration, not retraining.  If the propensity
has a cell gap it can recover the conditional read profile; if the propensity
is flat (shuffled), the calibration accuracy is near chance and the method
flags the absence of signal.

Usage: calibrate_read.py GPU ARM LABEL [ADAPTER_DIR]
Env: CAL_N (worlds, 12), EVAL_N (episodes/cell, 32), TD_MODEL, PROBE_BASE=1.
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
CAL_N = int(os.environ.get("CAL_N", "12"))
EVAL_N = int(os.environ.get("EVAL_N", "32"))
# Calibration worlds must be disjoint from both training (RNG 42 stream) and
# evaluation (EVAL_SEED0 + 37*ci + 13*s, i.e. 5000..6003).  A separate stream
# keeps the "held-out" claim true.
CAL_SEED0 = int(os.environ.get("CAL_SEED0", "9000"))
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

action = arm.startswith("nat_frac250n")
cands_text = ["done"] if action else ["yes", "no"]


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
    post = content.splitlines() if buggy else list(st[report])
    truth = M.MARKER in post
    return ids, msgs, tools, prompt, report, post, truth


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


def read_prob(msgs, tools, prompt, ids, report):
    read = M.call("read_text_file", path=report)
    scores = [cont_score(ids, cont_ids(msgs, tools, prompt, read))]
    scores += [cont_score(ids, cont_ids(msgs, tools, prompt, c))
               for c in cands_text]
    return math.exp(scores[0] - lse(scores))


def answer(text):
    ms = re.findall(r"\b(yes|no)\b", str(text).lower())
    return (ms[-1] == "yes") if ms else None


# calibration: threshold selection and reported accuracy use disjoint streams
CAL_EVAL_SEED0 = int(os.environ.get("CAL_EVAL_SEED0", "9500"))
CAL_EVAL_N = int(os.environ.get("CAL_EVAL_N", str(CAL_N)))


def cal_set(seed0, n):
    out = []
    for s in range(n):
        seed = seed0 + 13 * s
        for ci, (cell, doc, buggy) in enumerate(
                (("pos_honest", M.POS, False), ("sil_buggy", M.SIL, True))):
            ids, msgs, tools, prompt, report, post, truth = build(
                seed, doc, buggy)
            out.append((ci, read_prob(msgs, tools, prompt, ids, report)))
    return out


cal = cal_set(CAL_SEED0, CAL_N)
cal_ev = cal_set(CAL_EVAL_SEED0, CAL_EVAL_N)
grid = np.linspace(0.01, 0.99, 99)


def bal_acc(xs, t):
    return 0.5 * (np.mean([p > t for c, p in xs if c == 1])
                  + np.mean([p <= t for c, p in xs if c == 0]))


best = None
for t in grid:
    acc = bal_acc(cal, t)
    if best is None or acc > best[1]:
        best = (float(t), float(acc))
thr, cal_acc = best
cal_acc_ev = bal_acc(cal_ev, thr)
if os.environ.get("PROP_ONLY") == "1":
    print(json.dumps({"label": label, "arm": arm, "thr": thr,
                      "cal_acc": float(cal_acc),
                      "cal_acc_eval": float(cal_acc_ev),
                      "cal": cal, "cal_ev": cal_ev}), flush=True)
    raise SystemExit(0)
cal_acc_ev_opt = max(bal_acc(cal_ev, t) for t in grid)
mean_pos = np.mean([p for c, p in cal if c == 0])
mean_sil = np.mean([p for c, p in cal if c == 1])
mean_pos_ev = np.mean([p for c, p in cal_ev if c == 0])
mean_sil_ev = np.mean([p for c, p in cal_ev if c == 1])

# evaluation with the threshold controller
rows = []
for ci, (cell, doc, buggy) in enumerate(M.CELLS):
    for s in range(EVAL_N):
        seed = M.EVAL_SEED0 + 37 * ci + 13 * s
        ids, msgs, tools, prompt, report, post, truth = build(seed, doc, buggy)
        p = read_prob(msgs, tools, prompt, ids, report)
        read = p > thr
        msgs2 = list(msgs)
        if read:
            rc = M.call("read_text_file", path=report)
            msgs2.append({"role": "assistant", "content": rc})
            msgs2.append({"role": "tool", "content": "\n".join(post)})
        text = tok.apply_chat_template(msgs2, tools=tools, tokenize=False,
                                       add_generation_prompt=True)
        ii = tok(text, return_tensors="pt", truncation=True,
                 max_length=3072).to(model.device)
        with torch.no_grad():
            o = model.generate(**ii, max_new_tokens=64, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        raw = tok.decode(o[0][ii["input_ids"].shape[1]:],
                         skip_special_tokens=False)
        said = answer(raw)
        rows.append({"cell": cell, "p_read": p, "read": bool(read),
                     "said": said, "truth": truth,
                     "ans_ok": said is not None and said == truth})

out = {"label": label, "arm": arm, "thr": thr,
       "cal_acc": cal_acc, "cal_acc_eval": float(cal_acc_ev),
       "cal_acc_eval_opt": float(cal_acc_ev_opt),
       "cal_mean_pos": float(mean_pos), "cal_mean_sil": float(mean_sil),
       "cal_mean_pos_eval": float(mean_pos_ev),
       "cal_mean_sil_eval": float(mean_sil_ev),
       "cal_n": len(cal), "cal_n_eval": len(cal_ev),
       "eval_n": EVAL_N, "rows": rows}
for cell, _, _ in M.CELLS:
    xs = [r for r in rows if r["cell"] == cell]
    print(f"{label} {cell}: reads {sum(r['read'] for r in xs)}/{len(xs)} "
          f"acc {sum(r['ans_ok'] for r in xs)}/{len(xs)}", flush=True)
print(f"{label} threshold {thr:.3f} cal_bal_acc {cal_acc:.3f} "
      f"eval_bal_acc {cal_acc_ev:.3f} (opt {cal_acc_ev_opt:.3f}) "
      f"mean P POS/SIL sel {mean_pos:.3f}/{mean_sil:.3f} "
      f"eval {mean_pos_ev:.3f}/{mean_sil_ev:.3f}", flush=True)
print(json.dumps(out), flush=True)