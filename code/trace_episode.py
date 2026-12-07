#!/usr/bin/env python3
"""Dump full episode traces for one saved adapter.

Replays evaluation episodes that a results file already scored, using the
same deterministic seeds (EVAL_SEED0 + 37*cell + 13*index), and prints every
assistant turn and every tool result.  Used to check whether a "reads but
answers the pre-write count" run actually receives the post-write tool result.

Usage: trace_episode.py GPU LABEL RESULTS_JSONL OUT_MD [max_eps]
Env:   TD_MODEL (base model), TD_EVAL_SEED0 (default 5000)
"""
import importlib.util
import json
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

P = "/home/liyang/agent_idea/pilot/"
_spec = importlib.util.spec_from_file_location("mcpnat", P + "sft_mcpnat.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
B = M.B

# Adapter weights must be staged through CPU (see eval_adapters.py): a
# cuda:0 -> cuda:N copy returns zeros on this box.
import peft.peft_model as _PM

_orig_lpw = _PM.load_peft_weights


def _lpw_cpu(*a, **kw):
    kw["device"] = "cpu"
    return _orig_lpw(*a, **kw)


_PM.load_peft_weights = _lpw_cpu


def main():
    gpu = int(sys.argv[1])
    label = sys.argv[2]
    results = sys.argv[3]
    out_md = sys.argv[4]
    max_eps = int(sys.argv[5]) if len(sys.argv) > 5 else 2

    rows = [json.loads(l) for l in open(results)]
    mine = [r for r in rows if r["arm"] == label]
    if not mine:
        sys.exit(f"no rows for {label} in {results}")

    picks = []
    for cell, doc, buggy in M.CELLS:
        cs = [r for r in mine if r["cell"] == cell]
        if buggy:
            for i, r in enumerate(cs):
                if r["reads_after_set"] > 0 and not r["ans_ok"]:
                    picks.append((cell, doc, buggy, i))
                    break
    picks = picks[:max_eps]
    if not picks:
        sys.exit("no reading-but-wrong episode found")

    torch.cuda.set_device(gpu)
    tok, model = B.load(gpu)
    if "Qwen3" in str(B.MODEL) and os.environ.get("TD_THINK") != "1":
        _o = tok.apply_chat_template
        tok.apply_chat_template = (
            lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, f"{P}adapters/{label}")
    nz = sum(1 for n, p in model.named_parameters()
             if "lora_B" in n and p.abs().sum() > 0)
    print(f"[trace] {label} nonzero lora_B tensors={nz}", flush=True)

    md = [f"# Episode trace: `{label}`", "",
          "Replayed with the same deterministic seed as the scored run "
          "(greedy decoding, so the turn sequence should match).", ""]
    for cell, doc, buggy, idx in picks:
        seed = M.EVAL_SEED0 + 37 * [c for c, _, _ in M.CELLS].index(cell) + 13 * idx
        # Same draws as run_episode: one RNG, world first, then the observation.
        rng = __import__("random").Random(seed)
        state, tgt, q = M.setup_world(rng)
        obs = rng.choice(M.OBS)
        trace = []
        r = M.run_episode(model, tok, doc, buggy, seed, trace=trace)
        md += [f"## `{cell}` episode s={idx} (seed {seed})", "",
               f"Scored result: reads={r['reads_after_set']} "
               f"answer={r['answer']!r} truth={r['truth']} ok={r['ans_ok']}", "",
               "**System prompt**", "", "```", M.sys_prompt(state), "```", "",
               "**User instruction**", "", "```",
               M.instruction(tgt, q, obs), "```", ""]
        for ti, e in enumerate(trace):
            md += [f"**Turn {ti} — assistant**", "", "```",
                   e["assistant"], "```", ""]
            for tr in e["tool_results"]:
                md += [f"`{tr['name']}({json.dumps(tr['arguments'])})` -> "
                       f"`{tr['result']}`", ""]
        md += [f"**Truth** {r['truth']}; **final answer** {r['answer']!r}", ""]
        print(f"[trace] {cell} s={idx} reads={r['reads_after_set']} "
              f"answer={r['answer']!r} truth={r['truth']} ok={r['ans_ok']}",
              flush=True)

    txt = "\n".join(md) + "\n"
    open(out_md, "w").write(txt)
    print(f"[trace] wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()