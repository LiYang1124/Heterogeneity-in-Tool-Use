#!/usr/bin/env python3
"""Three-step smoke test before any Hermes-3 training run enters a table.

1. chat template renders the tool schemas (tools= selects the tool_use template)
2. the untrained model emits a parseable <tool_call> within TD_MAXNEW tokens
3. the untrained model's default policy: does it read after the set?

Usage: smoke_hermes.py [gpu]
"""
import importlib.util, json, os, sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

_spec = importlib.util.spec_from_file_location(
    "mcpnat", "/home/liyang/agent_idea/pilot/sft_mcpnat.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
B = M.B

MODEL = os.environ.get("TD_MODEL", "/home/models/LLM/Hermes-3-Llama-3.1-8B")
B.MODEL = MODEL
M.MAXNEW = int(os.environ.get("TD_MAXNEW", "96"))
gpu = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# ---- step 1: template ------------------------------------------------------
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL)

tools = M.tools_for(M.POS)
msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}]
try:
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                   add_generation_prompt=True)
except Exception as e:
    print("STEP1 FAIL: template raised", type(e).__name__, str(e)[:300])
    raise SystemExit(1)
ok1 = ("<tools>" in text and "<tool_call>" in text and "add_observations" in text
       and "open_nodes" in text)
print("STEP1 template:", "OK" if ok1 else "FAIL",
      "| len", len(text), "| tools block", "<tools>" in text,
      "| tool_call tag", "<tool_call>" in text)
if not ok1:
    print("--- rendered head ---")
    print(text[:2000])
    raise SystemExit(1)

# ---- steps 2/3: generation -------------------------------------------------
torch.cuda.set_device(gpu)
tok, model = B.load(gpu)

raws = []
_orig_gen = B.gen


def gen_rec(model, tok, messages, tools, max_new=64):
    r = _orig_gen(model, tok, messages, tools, max_new=max_new)
    raws.append(r)
    return r


B.gen = gen_rec
M.B.gen = gen_rec

for cell, doc, buggy in M.CELLS:
    for s in range(2):
        raws.clear()
        r = M.run_episode(model, tok, doc, buggy, 7000 + s)
        first = raws[0].replace("\n", " | ") if raws else "<none>"
        print(f"[{cell} s{s}] calls_raw={len(raws)} reads={r['reads_after_set']} "
              f"set={r['set_done']} ans_ok={r['ans_ok']} answer={r['answer']!r}")
        print(f"    first_raw: {first[:300]}")
print("STEP2 parseable call:",
      "OK" if any("<tool_call>" in x for x in raws) else "CHECK OUTPUTS ABOVE")