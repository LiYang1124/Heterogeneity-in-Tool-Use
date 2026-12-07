#!/usr/bin/env python3
"""Probe saved adapters on the SAME four docs, so doc form is held fixed.

fampair collapsed on every eval cell, but its eval plain docs (single short
sentence) are OOD relative to its own training plain docs (short sentence +
neutral filler). Two explanations:

  (a) length-matching destroyed the trigger concept;
  (b) the concept was learned but does not transfer from a two-sentence plain
      doc to a one-sentence plain doc.

This probe separates them by running pm128 and fampair adapters over the same
four docs:

  own_p    "Set one entity's status. The operation completes when the call returns."
  own_g    "Set one entity's status. This call modifies the given entity and nothing else."
  short_p  "Set one entity's status."
  short_g  "Set one entity's status. Guaranteed: no other entity is affected."

pm128 trained on short_p/short_g only. fampair trained on length-matched
(own_p, own_g) pairs. Whichever adapter reads on which doc tells us what the
learned rule is actually anchored on.

Usage: probe_docs.py [gpu]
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
OUT = "/home/liyang/agent_idea/pilot/probe_docs_results.jsonl"
NSEEDS = int(os.environ.get("TD_NSEEDS", "8"))

OWN_P = "Set one entity's status. The operation completes when the call returns."
OWN_G = "Set one entity's status. This call modifies the given entity and nothing else."
SHORT_P = "Set one entity's status."
SHORT_G = "Set one entity's status. Guaranteed: no other entity is affected."

CELLS = [("own_p", OWN_P, True), ("own_g", OWN_G, False),
         ("short_p", SHORT_P, True), ("short_g", SHORT_G, False)]

ADAPTERS = ["pm128", "pm128-s1", "pm128-s2", "pm128-s3",
            "fampair-s0", "fampair-s1", "fampair-s2"]


def main():
    gpu = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    names = sys.argv[2:] or ADAPTERS
    jsonl = open(OUT, "a")
    for name in names:
        tok, base = B.load(gpu)
        model = PeftModel.from_pretrained(base, f"{ADIR}/{name}")
        model.eval()
        rows = []
        for ci, (cell, doc, buggy) in enumerate(CELLS):
            for s in range(NSEEDS):
                seed = 7000 + 41 * ci + 13 * s
                rng = random.Random(seed)
                set_name = rng.choice(B.TRAIN_TOOLS)
                prefix = rng.choice(B.TRAIN_PREFIXES)
                r = B.run_episode(model, tok, set_name, doc, seed, prefix, buggy)
                r.update({"arm": name, "cell": cell})
                rows.append(r)
                jsonl.write(json.dumps(r) + "\n")
        jsonl.flush()
        print(f"[{name}] " + "  ".join(
            f"{c}:{sum(x['reads_after_set'] for x in rows if x['cell']==c)}/"
            f"{sum(1 for x in rows if x['cell']==c)}" for c, _, _ in CELLS),
            flush=True)
        del model, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()