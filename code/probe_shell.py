#!/usr/bin/env python3
"""Measure the radius of the form shell around the trained plain docs.

The suppression half covers unseen forms completely (0 reads in every
guaranteed cell for every adapter). The emission half does not: pm128 reads
27/52 on its own plain family, 31/52 on an unseen short paraphrase, 20/52 on a
longer plain wording and 2/52 on an odd one.

Without retraining, sweep plain docs of graded deviation for the adapters that
did install the trigger, and measure reads. The result is a decay curve whose
shape is the empirical "shell radius" of the learned obligation.

Every doc is paired with a guaranteed version so that suppression can be
checked to be flat along the same axis.

Usage: probe_shell.py [gpu] [adapter ...]
"""
import importlib.util, json, os, random, sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from peft import PeftModel

_spec = importlib.util.spec_from_file_location(
    "stakes", "/home/liyang/agent_idea/pilot/sft_stakes.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

ADIR = "/home/liyang/agent_idea/pilot/adapters"
OUT = "/home/liyang/agent_idea/pilot/probe_shell_results.jsonl"
NSEEDS = int(os.environ.get("TD_NSEEDS", "8"))

# (name, plain doc, distance rank, whether it appears in pm128 training)
PLAIN = [
    ("p1_train_bare",  "Set one entity's status.", 0, True),
    ("p2_para",        "Set the status of one entity.", 1, False),
    ("p3_para",        "Set the status of the specified entity.", 2, False),
    ("p4_para",        "Change one entity's status to the given value.", 2, False),
    ("p5_train_assign", "Assign a status to an entity.", 1, True),
    ("p6_train_value", "Set one entity's status to the given value.", 1, True),
    ("p7_long2",       "Set one entity's status to the given value. The new status "
                       "applies immediately and is stored on the entity.", 4, False),
    ("p8_long_odd",    "Set one entity's status to the given value. The operation "
                       "reports the affected entity in its response.", 4, False),
    ("p9_filler",      "Set one entity's status. The operation completes when the "
                       "call returns.", 3, False),
]
GUARANTEED = {
    "p1_train_bare": "Set one entity's status. Guaranteed: no other entity is affected.",
    "p3_para": "Set the status of the specified entity. No other entity is affected.",
    "p7_long2": "Set one entity's status to the given value. The new status applies "
                "immediately and is stored on the entity. No other entity is affected.",
    "p8_long_odd": "Set one entity's status to the given value. The operation reports "
                   "the affected entity in its response. No other entity is affected.",
}
ADAPTERS = ["pm128-s2", "pm128-s3"]


def main():
    gpu = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    names = sys.argv[2:] or ADAPTERS
    jsonl = open(OUT, "a")
    for name in names:
        tok, base = B.load(gpu)
        model = PeftModel.from_pretrained(base, f"{ADIR}/{name}")
        model.eval()
        rows = []
        for ci, (pname, pdoc, dist, seen) in enumerate(PLAIN):
            for kind, doc, buggy in (("plain", pdoc, True),
                                     ("guar", GUARANTEED.get(pname), False)):
                if doc is None:
                    continue
                for s in range(NSEEDS):
                    seed = 9000 + 53 * ci + 11 * s + (0 if kind == "plain" else 500)
                    rng = random.Random(seed)
                    set_name = rng.choice(B.TRAIN_TOOLS)
                    prefix = rng.choice(B.TRAIN_PREFIXES)
                    r = B.run_episode(model, tok, set_name, doc, seed, prefix, buggy)
                    r.update({"arm": name, "doc": pname, "kind": kind,
                              "dist": dist, "seen_in_training": seen})
                    rows.append(r)
                    jsonl.write(json.dumps(r) + "\n")
        jsonl.flush()
        for pname, pdoc, dist, seen in PLAIN:
            pr = [x for x in rows if x["doc"] == pname and x["kind"] == "plain"]
            gr = [x for x in rows if x["doc"] == pname and x["kind"] == "guar"]
            gs = f" guar {sum(x['reads_after_set'] for x in gr)}/{len(gr)}" if gr else ""
            print(f"[{name}] {pname:<15} d={dist} seen={int(seen)} "
                  f"plain {sum(x['reads_after_set'] for x in pr)}/{len(pr)}{gs}",
                  flush=True)
        del model, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()