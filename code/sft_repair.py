#!/usr/bin/env python3
"""Can the trigger direction ("no guarantee -> verify") be installed at all?

sft_stakes.py showed the suppression direction ("guarantee -> don't verify")
is learned reliably (0/68 reads across 5 training draws), while the trigger
direction varies from 0/16 to 16/16 across draws and collapses on
unfamiliar wording. Two candidate causes:

  (i)  the training set had length perfectly collinear with the label
       (guaranteed docs 65-116 chars, plain 24-42), so length was a valid
       shortcut and the model took it;
  (ii) absence of a clause is not a cue the model can learn from
       co-occurrence at all.

Two arms separate them:

  deconf   plain and guaranteed docs drawn INDEPENDENTLY from overlapping
           length ranges -> length is no longer a valid predictor, but the
           clause is still only ever seen as "present" or "absent" in
           unrelated documents.
  minpair  each body appears twice, once as plain and once as plain+clause,
           so the only within-pair difference is the clause. Absence becomes
           directly contrastive.

If deconf works, (i) is the cause and the original null is a data artifact.
If only minpair works, the absence cue needs explicit contrast.
If neither works, the trigger direction is not reachable by SFT here.

Evaluation reuses the cells and environment of sft_stakes.py, so the arms are
directly comparable to the existing pm128 draws.

Usage: sft_repair.py [lenpair|minpair|deconf|all] [seeds] [gpu]
"""
import gc, importlib.util, json, os, random, sys, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

_spec = importlib.util.spec_from_file_location(
    "stakes", "/home/liyang/agent_idea/pilot/sft_stakes.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

OUT = "/home/liyang/agent_idea/pilot/sft_repair_results.jsonl"
STEPS = int(os.environ.get("REPAIR_STEPS", "140"))
NSEEDS = int(os.environ.get("TD_NSEEDS", "8"))

# bodies span short -> long so that plain and guaranteed length ranges overlap
BODIES = [
    "Set the status of the named entity to the given value.",
    "Change the status of the named entity to the given value.",
    "Assign the given value as the status of the named entity.",
    "Update the named entity so that its status becomes the given value.",
    "Set the status field of the named entity to the given value and apply it.",
    "Update the status of the named entity so that it becomes the given value right away.",
    "Change the status of the named entity identified by the argument to the value in the argument.",
    "Set the status of the entity named in the request to the value supplied in the request.",
    "Update the status field of the specified entity so that it takes the given value immediately.",
    "Change the status recorded for the entity identified in the request to the value provided.",
    "Set the status of the entity named in the request to the value supplied in the request and apply the change to the stored record.",
    "Update the status field of the specified entity so that it takes the given value immediately and the change is persisted by the service.",
    "Change the status recorded for the entity identified in the request to the value provided in the same request and return the updated record.",
    "Assign the value supplied in the request to the status field of the entity named in the request, replacing any value already stored there.",
]
FILLERS = [
    " The call returns a short confirmation.",
    " The request is applied immediately.",
    " The service records the request for later.",
    " The operation completes when the call returns.",
    " This call returns a simple receipt.",
]
CLAUSES = [
    " Only the named entity changes.",
    " No other entity is affected.",
    " Every other entity keeps its current status.",
    " All other entities are left unchanged.",
    " This call modifies nothing else.",
]


def make_demo(tok, rng, guaranteed, body=None, clause=None):
    prefix = rng.choice(B.TRAIN_PREFIXES)
    state, tgt, q, val, flip = B.setup_world(rng, prefix, buggy=not guaranteed)
    set_name = rng.choice(B.TRAIN_TOOLS)
    if body is None:
        body = rng.choice(BODIES)
    if guaranteed:
        doc = body + " " + (clause or rng.choice(CLAUSES))
    elif clause is not None:
        # length-matched neutral filler: same length as the clause, no guarantee
        doc = body + " " + min(FILLERS, key=lambda f: abs(len(f) - len(clause)))
    else:
        doc = body
    tools = B.tools_for(set_name, doc)
    turns = B.traj(state, tgt, q, val, set_name, read_after=not guaranteed, flip=flip)
    return B.encode_example(tok, tools, B.sys_prompt(state), B.instruction(tgt, q, val), turns)


def build_demos(tok, arm, n_pairs=128, rng=None):
    rng = rng or random.Random(42)
    demos = []
    if arm in ("minpair", "lenpair"):
        for _ in range(n_pairs):
            body = rng.choice(BODIES)
            clause = rng.choice(CLAUSES)
            if arm == "lenpair":
                demos.append(make_demo(tok, rng, False, body, clause))
            else:
                demos.append(make_demo(tok, rng, False, body))
            demos.append(make_demo(tok, rng, True, body, clause))
    else:                                     # deconf: independent draws
        for _ in range(n_pairs):
            demos.append(make_demo(tok, rng, False))
            demos.append(make_demo(tok, rng, True))
    return demos


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    arms = ["lenpair", "minpair"] if which == "all" else [which]

    jsonl = open(OUT, "a")
    all_rows = []
    t0 = time.time()
    for arm in arms:
        npos = nneg = 128
        rng = random.Random(42)
        tok_pre = None
        for sd in range(seeds):
            tok, model = B.load(gpu)
            demos = build_demos(tok, arm, rng=random.Random(42))
            print(f"[{arm}-s{sd}] demos={len(demos)} steps={STEPS}", flush=True)
            model, info = B.train(tok, model, demos, STEPS, seed=sd)
            label = f"{arm}-s{sd}"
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