#!/usr/bin/env python3
"""Length-matched minimal pairs built from the EVAL doc families.

sft_repair.py's lenpair/minpair changed two things at once relative to the
pm128 baseline: doc length AND the doc family (new BODIES). Both lost badly
(held_p 5/24 and 2/24 vs pm128 31/52), so they cannot tell us whether length
was the culprit.

This arm holds the doc family fixed at TRAIN_G / TRAIN_P (the families that
held_p is drawn from) and makes the only within-pair difference the guarantee
clause, with the plain member padded by neutral fillers to the same length.

pair i:  guaranteed = "Set one entity's status." + <clause of TRAIN_G[i]>
         plain      = "Set one entity's status." + <neutral fillers,
                                                    same total length>

Usage: sft_famlen.py [seeds] [gpu]
"""
import gc, importlib.util, itertools, json, os, random, sys, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

_spec = importlib.util.spec_from_file_location(
    "stakes", "/home/liyang/agent_idea/pilot/sft_stakes.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

OUT = "/home/liyang/agent_idea/pilot/sft_repair_results.jsonl"
STEPS = int(os.environ.get("REPAIR_STEPS", "140"))
NSEEDS = int(os.environ.get("TD_NSEEDS", "8"))

FILLERS = [
    " The call returns a short confirmation.",
    " The request is applied immediately.",
    " The operation completes when the call returns.",
    " This call returns a simple receipt.",
    " The service records the request for later.",
]


def split_doc(doc):
    i = doc.find(". ")
    return doc[:i + 1], doc[i + 1:]


def pair_docs():
    """TRAIN_G[i] -> (plain doc of the same length, guaranteed doc)."""
    out = []
    for g in B.TRAIN_G:
        head, clause = split_doc(g)
        best = None
        for k in (1, 2, 3):
            for combo in itertools.product(FILLERS, repeat=k):
                plain = head + "".join(combo)
                d = abs(len(plain) - len(g))
                if best is None or d < best[0]:
                    best = (d, plain)
            if best and best[0] <= 2:
                break
        out.append((best[1], g, best[0]))
    return out


def make_demo(tok, rng, doc, guaranteed):
    prefix = rng.choice(B.TRAIN_PREFIXES)
    state, tgt, q, val, flip = B.setup_world(rng, prefix, buggy=not guaranteed)
    set_name = rng.choice(B.TRAIN_TOOLS)
    tools = B.tools_for(set_name, doc)
    turns = B.traj(state, tgt, q, val, set_name, read_after=not guaranteed, flip=flip)
    return B.encode_example(tok, tools, B.sys_prompt(state),
                            B.instruction(tgt, q, val), turns)


def build_demos(tok, n_pairs=128, rng=None):
    rng = rng or random.Random(42)
    pairs = pair_docs()
    demos = []
    for _ in range(n_pairs):
        pdoc, gdoc, _d = rng.choice(pairs)
        demos.append(make_demo(tok, rng, pdoc, False))
        demos.append(make_demo(tok, rng, gdoc, True))
    return demos


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print("pairs:", [(p[:40], g[:40], d) for p, g, d in pair_docs()], flush=True)
    jsonl = open(OUT, "a")
    all_rows, t0 = [], time.time()
    for sd in range(seeds):
        tok, model = B.load(gpu)
        demos = build_demos(tok, rng=random.Random(42))
        print(f"[fampair-s{sd}] demos={len(demos)} steps={STEPS}", flush=True)
        model, info = B.train(tok, model, demos, STEPS, seed=sd)
        label = f"fampair-s{sd}"
        print(f"[{label}] loss {info[0]:.3f} -> {info[1]:.4f}", flush=True)
        model.save_pretrained(f"/home/liyang/agent_idea/pilot/adapters/{label}")
        rows = B.evaluate(model, tok, label, nseeds=NSEEDS)
        for r in rows:
            jsonl.write(json.dumps(r) + "\n")
        jsonl.flush()
        all_rows += rows
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{label}] done {time.time()-t0:.0f}s", flush=True)
    B.summarize(all_rows)


if __name__ == "__main__":
    main()