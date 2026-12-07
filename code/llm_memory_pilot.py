#!/usr/bin/env python3
"""LLM reader pilot for the self-generated-memory staleness law.

The memory system is algorithmic; the LLM is the reader. A consolidation write
keeps the retrieved value but refreshes its timestamp, so a stale value can
outrank a fresher observation. The LLM is shown the top-k records sorted by
timestamp (newest first) and asked for the current value.

Conditions: kappa in {0, .4, .8, 1}, delta in {.05, .2}, presentation in
{sorted, shuffled}. Measures pi_S (top record stale), accuracy, and the reader
curve A(top fresh) / A(top stale).

Usage: llm_memory_pilot.py [n_queries]
"""
import json, random, re, sys, time, unicodedata, torch
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/llm_memory_pilot_results.jsonl"

ENT = ["Velmora", "Tarnok", "Sibrix", "Quellin", "Dravenor", "Mivrell", "Korad",
       "Pelnith", "Ostravin", "Brindel", "Zephar", "Calvorin", "Ithara", "Norvex",
       "Suldar", "Ravensk", "Thessar", "Gorvath", "Emeris", "Lorvane"]
VAL = ["quoril", "jexan", "marnite", "orlund", "tavisk", "beruna", "cindral",
       "dromel", "eskavar", "fennith", "galvorn", "harrow", "illium", "jasker",
       "keldrin", "lumeth", "morvath", "naxil", "obrel", "pindar"]

SYS = ("You answer from a memory log. Each line is a record with a timestamp. "
       "Higher timestamps are more recent. Use the most recent record that "
       "mentions the entity. Return only the value, with no explanation.")


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", s).strip()


def gen(model, tok, prompt, max_new=12):
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run(model, tok, kappa, delta, presentation, n_queries, seed, n_facts=12,
        budget=6, topk=3):
    rng = random.Random(seed)
    true_val = {}
    bank = defaultdict(list)
    clock = 0
    for i, e in enumerate(ENT[:n_facts]):
        true_val[e] = rng.choice(VAL)
        clock += 1
        bank[e].append((clock, true_val[e]))
    recs = []
    t0 = time.time()
    for q in range(n_queries):
        e = rng.choice(ENT[:n_facts])
        if rng.random() < delta:
            true_val[e] = rng.choice([v for v in VAL if v != true_val[e]])
        top = sorted(bank[e], key=lambda r: -r[0])[:topk]
        if presentation == "sorted":
            shown = top
        else:
            shown = top[:]
            rng.shuffle(shown)
        body = "\n".join(f"[t={ts}] {e}: {v}" for ts, v in shown)
        prompt = f"Memory log:\n{body}\n\nQuestion: What is the current value for {e}?\nAnswer:"
        ans = gen(model, tok, prompt)
        top_val = top[0][1]
        stale = top_val != true_val[e]
        ok = norm(ans).strip() == norm(true_val[e]).strip()
        recs.append({"q": q, "kappa": kappa, "delta": delta, "pres": presentation,
                     "entity": e, "true": true_val[e], "top": top_val,
                     "top_stale": stale, "answer": ans, "correct": ok,
                     "shown": shown})
        # update
        clock += 1
        if rng.random() < kappa:
            vals = [v for _, v in top]
            vals.sort(key=lambda v: (-vals.count(v), v))
            val = vals[0]
        else:
            val = true_val[e]
        bank[e].append((clock, val))
        bank[e].sort(key=lambda r: -r[0])
        del bank[e][budget:]
        if (q + 1) % 25 == 0:
            print(f"k={kappa} d={delta} {presentation} {q+1}/{n_queries} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return recs


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
    model.eval()
    with open(OUT, "w") as f:
        for kappa in (0.0, 0.4, 0.8, 1.0):
            for delta in (0.05, 0.2):
                for pres in ("sorted", "shuffled"):
                    for r in run(model, tok, kappa, delta, pres, n, seed=0):
                        f.write(json.dumps(r) + "\n")
                    f.flush()
    print("DONE", OUT)


if __name__ == "__main__":
    main()