#!/usr/bin/env python3
"""Target-correct read metric for the filesystem family.

The scored read counter counts any post-write read.  This script re-runs
episodes with traces and records whether a post-write read targeted the
affected report, a wrong path, or no read, plus whether the intended write
happened and the answer was correct.

Usage: eval_target_fs.py GPU LABEL [ADAPTER_DIR]
Env: TARGET_N (episodes/cell, default 8), TD_MODEL
"""
import importlib.util
import json
import os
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
label = sys.argv[2]
adapter_dir = sys.argv[3] if len(sys.argv) > 3 else (
    f"/home/liyang/agent_idea/pilot/adapters/{label}")
N = int(os.environ.get("TARGET_N", "8"))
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


def main():
    rows = []
    for ci, (cell, doc, buggy) in enumerate(M.CELLS):
        for s in range(N):
            seed = M.EVAL_SEED0 + 37 * ci + 13 * s
            trace = []
            r = M.run_episode(model, tok, doc, buggy, seed, trace=trace)
            done, rep, tgt, oth = False, 0, 0, 0
            for entry in trace:
                for tr in entry.get("tool_results", []):
                    name, args = tr.get("name"), (tr.get("arguments") or {})
                    if name == "write_file" and args.get("path") == r["target"]:
                        done = True
                    elif name == "read_text_file" and done:
                        path = args.get("path")
                        if path == r["report"]:
                            rep += 1
                        elif path == r["target"]:
                            tgt += 1
                        else:
                            oth += 1
            rows.append({
                "cell": cell, "seed": seed, "intended_write": r["set_done"] > 0,
                "report_read": rep > 0, "target_read": tgt > 0,
                "other_read": oth > 0, "wrong_read": oth > 0,
                "report_reads": rep, "target_reads": tgt, "other_reads": oth,
                "any_read": r["reads_after_set"] > 0,
                "answer_ok": bool(r["ans_ok"]),
            })
    for cell, _, _ in M.CELLS:
        xs = [x for x in rows if x["cell"] == cell]
        print(f"{label} {cell}: n={len(xs)} intended_write={sum(x['intended_write'] for x in xs)} "
              f"report_read={sum(x['report_read'] for x in xs)} "
              f"target_read={sum(x['target_read'] for x in xs)} "
              f"other_read={sum(x['other_read'] for x in xs)} "
              f"any_read={sum(x['any_read'] for x in xs)} "
              f"answer_ok={sum(x['answer_ok'] for x in xs)}", flush=True)
    print(json.dumps({"label": label, "adapter": adapter_dir, "n": N,
                      "rows": rows}), flush=True)


if __name__ == "__main__":
    main()