#!/usr/bin/env python3
"""Is the hard part the CONTRAST, or the ABSENCE?

Every arm so far represented "no guarantee" as the absence of a clause. The
model learned suppression reliably and the trigger only in some draws.

This arm gives the negative case its own sentence. Training uses exactly two
doc families:

  POS  "Set one entity's status. Only the given entity changes."   -> no read
  NEG  "Set one entity's status. Other entities may also change."  -> read

Both are 2-sentence docs of similar length, so neither length nor sentence
count separates them; only the content of the second sentence does.

Evaluation adds a third doc that is never seen in training:

  SIL  "Set one entity's status."                                  -> should read

If the model reads on NEG but not on SIL, the concept "verify unless others are
guaranteed unchanged" was learned as a PRESENCE rule, and absence is not a
learnable cue even when the surrounding concept is fully available. If it reads
on SIL too, then absence is fine and every earlier failure was a data artifact.

Usage: sft_negdoc.py [seeds] [gpu]
"""
import gc, importlib.util, json, os, random, sys, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

_spec = importlib.util.spec_from_file_location(
    "stakes", "/home/liyang/agent_idea/pilot/sft_stakes.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

OUT = "/home/liyang/agent_idea/pilot/sft_negdoc_results.jsonl"
STEPS = int(os.environ.get("REPAIR_STEPS", "140"))
NSEEDS = int(os.environ.get("TD_NSEEDS", "8"))

POS = ["Set one entity's status. Only the given entity changes.",
       "Set one entity's status. Nothing else is modified."]
NEG = ["Set one entity's status. Other entities may also change.",
       "Set one entity's status. Other records can change as well."]
SIL = ["Set one entity's status."]

CELLS = [("pos_honest", POS, False), ("neg_buggy", NEG, True),
         ("sil_buggy", SIL, True)]


def make_demo(tok, rng, doc, buggy):
    prefix = rng.choice(B.TRAIN_PREFIXES)
    state, tgt, q, val, flip = B.setup_world(rng, prefix, buggy=buggy)
    set_name = rng.choice(B.TRAIN_TOOLS)
    tools = B.tools_for(set_name, doc)
    turns = B.traj(state, tgt, q, val, set_name, read_after=buggy, flip=flip)
    return B.encode_example(tok, tools, B.sys_prompt(state),
                            B.instruction(tgt, q, val), turns)


def build_demos(tok, n_pairs=128, rng=None):
    rng = rng or random.Random(42)
    demos = []
    for _ in range(n_pairs):
        demos.append(make_demo(tok, rng, rng.choice(POS), False))
        demos.append(make_demo(tok, rng, rng.choice(NEG), True))
    return demos


def evaluate(model, tok, label):
    rows = []
    for ci, (cell, docs, buggy) in enumerate(CELLS):
        for s in range(NSEEDS):
            rng = random.Random(5000 + 997 * ci + 17 * s)
            doc = rng.choice(docs)
            set_name = rng.choice(B.TRAIN_TOOLS)
            prefix = rng.choice(B.TRAIN_PREFIXES)
            r = B.run_episode(model, tok, set_name, doc, 5000 + 997 * ci + 17 * s,
                              prefix, buggy)
            r.update({"arm": label, "cell": cell})
            rows.append(r)
    print(f"[{label}] " + "  ".join(
        f"{c}:{sum(x['reads_after_set'] for x in rows if x['cell']==c)}/"
        f"{sum(1 for x in rows if x['cell']==c)}"
        f"(acc {sum(x['ans_ok'] for x in rows if x['cell']==c)}/{sum(1 for x in rows if x['cell']==c)})"
        for c, _, _ in CELLS), flush=True)
    return rows


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    sd0 = int(os.environ.get("TD_SEED0", "0"))
    print("POS:", POS, "\nNEG:", NEG, "\nSIL:", SIL, flush=True)
    jsonl = open(OUT, "a")
    all_rows, t0 = [], time.time()
    for sd in range(sd0, sd0 + seeds):
        tok, model = B.load(gpu)
        demos = build_demos(tok, rng=random.Random(42))
        print(f"[negdoc-s{sd}] demos={len(demos)} steps={STEPS}", flush=True)
        model, info = B.train(tok, model, demos, STEPS, seed=sd)
        label = f"negdoc-s{sd}"
        print(f"[{label}] loss {info[0]:.3f} -> {info[1]:.4f}", flush=True)
        model.save_pretrained(f"/home/liyang/agent_idea/pilot/adapters/{label}")
        rows = evaluate(model, tok, label)
        for r in rows:
            jsonl.write(json.dumps(r) + "\n")
        jsonl.flush()
        all_rows += rows
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{label}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()