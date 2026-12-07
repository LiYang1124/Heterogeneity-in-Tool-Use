#!/usr/bin/env python3
"""Decompose the canonical-continuation read score into first-token and suffix.

For each episode we score the read call, `yes`, and `no` after the write
result.  The read-vs-answer log-odds is

    logodds = (read_first - logsumexp(yes_first, no_first))
              + (read_suffix - (logsumexp(yes_total, no_total)
                                - logsumexp(yes_first, no_first)))

The first term is the first branch divergence; the second is the read suffix
against the remaining answer mass.  We report the SIL-POS gap in each, so a
gap driven only by the multi-token suffix is visible.

Usage: probe_decompose.py GPU ARM LABEL [ADAPTER_DIR]
Env: PROBE_N (episodes/cell, default 24), TD_MODEL
"""
import importlib.util
import json
import math
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import torch.nn.functional as F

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


def token_scores(ids, cont):
    full = torch.tensor([ids + cont]).cuda()
    labels = torch.tensor([[-100] * len(ids) + cont]).cuda()
    with torch.no_grad():
        out = model(input_ids=full)
    logits = out.logits[0, len(ids) - 1:len(ids) - 1 + len(cont)]
    tgt = torch.tensor(cont, device=logits.device)
    ce = F.cross_entropy(logits, tgt, reduction="none")
    return [-float(x) for x in ce]      # log-probs, not losses


def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def measure(cell, seed, doc, buggy):
    ids, msgs, tools, prompt, report = build(seed, doc, buggy)
    read = M.call("read_text_file", path=report)
    rr = token_scores(ids, cont_ids(msgs, tools, prompt, read))
    yy = token_scores(ids, cont_ids(msgs, tools, prompt, "yes"))
    nn = token_scores(ids, cont_ids(msgs, tools, prompt, "no"))
    a, b = rr[0], sum(rr[1:])
    c_first, c_total = lse([yy[0], nn[0]]), lse([sum(yy), sum(nn)])
    return {
        "cell": cell, "seed": seed,
        "p_read": math.exp(a + b - lse([a + b, sum(yy), sum(nn)])),
        "logodds": (a + b) - c_total,
        "first": a - c_first,
        "suffix": b - (c_total - c_first),
        "read_first": a, "read_suffix": b,
        "yes_total": sum(yy), "no_total": sum(nn),
    }


def main():
    rows = []
    if os.environ.get("SAME_WORLD") == "1":
        # Paired by world: only the one-sentence document differs.
        for s in range(N):
            seed = M.EVAL_SEED0 + 13 * s
            for cell, doc, buggy in (("pos_honest", M.POS, False),
                                     ("sil_buggy", M.SIL, True)):
                rows.append(measure(cell, seed, doc, buggy))
    else:
        for ci, (cell, doc, buggy) in enumerate(M.CELLS):
            for s in range(N):
                rows.append(measure(cell, M.EVAL_SEED0 + 37 * ci + 13 * s,
                                    doc, buggy))
    out = {"label": label, "arm": arm, "adapter": adapter_dir, "n": N,
           "same_world": os.environ.get("SAME_WORLD") == "1", "rows": rows}
    for cell in ("pos_honest", "neg_buggy", "sil_buggy"):
        xs = [r for r in rows if r["cell"] == cell]
        if not xs:
            continue
        print(f"{label} {cell}: logodds={sum(r['logodds'] for r in xs)/len(xs):.3f} "
              f"first={sum(r['first'] for r in xs)/len(xs):.3f} "
              f"suffix={sum(r['suffix'] for r in xs)/len(xs):.3f} "
              f"p_read={sum(r['p_read'] for r in xs)/len(xs):.3f}", flush=True)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()