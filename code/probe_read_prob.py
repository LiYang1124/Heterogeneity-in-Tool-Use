#!/usr/bin/env python3
"""Read-branch probability at the decision point (filesystem family).

The scored read metric is call-level greedy.  A tool call is many tokens, so
its sequence probability can sit below a one-token "yes"/"no" even when the
model assigns the read branch substantial mass.  This probe scores the three
canonical continuations after the write result -- the read call, "yes", "no"
-- and reports P(read) = softmax(read, yes, no) per cell.

Usage: probe_read_prob.py GPU ARM LABEL [ADAPTER_DIR]
"""
import importlib.util
import json
import math
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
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
N = int(os.environ.get("PROBE_N", "12"))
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


def build(gpu_seed, doc, buggy):
    rng = random.Random(gpu_seed)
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
    return ids, msgs, tools, prompt


def cont_ids(msgs, tools, prompt, content):
    nxt = tok.apply_chat_template(
        msgs + [{"role": "assistant", "content": content}],
        tools=tools, tokenize=False, add_generation_prompt=False)
    delta = nxt[len(prompt):]
    return tok(delta, add_special_tokens=False)["input_ids"]


def score(ids, cont):
    full = torch.tensor([ids + cont]).cuda()
    labels = torch.tensor([[-100] * len(ids) + cont]).cuda()
    with torch.no_grad():
        out = model(input_ids=full, labels=labels)
    # out.loss is the mean over the supervised continuation tokens.
    return -float(out.loss) * len(cont)


def main():
    out = []
    for ci, (cell, doc, buggy) in enumerate(M.CELLS):
        for s in range(N):
            seed = M.EVAL_SEED0 + 37 * ci + 13 * s
            ids, msgs, tools, prompt = build(seed, doc, buggy)
            report = M.setup_world(random.Random(seed))[2]
            read = M.call("read_text_file", path=report)
            conts = [cont_ids(msgs, tools, prompt, x) for x in (read, "yes", "no")]
            ss = [score(ids, c) for c in conts]
            m = max(ss)
            probs = [math.exp(x - m) for x in ss]
            z = sum(probs)
            probs = [p / z for p in probs]
            out.append({"cell": cell, "seed": seed, "p_read": probs[0],
                        "p_yes": probs[1], "p_no": probs[2],
                        "read_len": len(conts[0])})
    for cell, _, _ in M.CELLS:
        xs = [r["p_read"] for r in out if r["cell"] == cell]
        print(f"{label} {cell}: p_read mean={sum(xs)/len(xs):.3f} "
              f"min={min(xs):.3f} max={max(xs):.3f} "
              f">0.5={sum(x>0.5 for x in xs)}/{len(xs)}", flush=True)
    print(json.dumps({"label": label, "arm": arm, "adapter": adapter_dir,
                      "n": N, "rows": out}), flush=True)


if __name__ == "__main__":
    main()