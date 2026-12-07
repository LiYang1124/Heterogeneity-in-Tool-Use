#!/usr/bin/env python3
"""Declarative-vs-procedural probe on the reversed-order conflict.

Baseline (validity_pilot): with the latest fact presented first and the obsolete
fact last, Qwen2.5-7B answers the obsolete value and ignores the stated
"higher number = newer" rule. This probe asks whether the rule is available
(number probe), bindable to facts (fact probe), and usable when forced/marked.
"""
import importlib.util, json, random, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

VP = "/home/liyang/agent_idea/pilot/validity_pilot.py"
MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/validity_probe_results.jsonl"

spec = importlib.util.spec_from_file_location("vp", VP)
vp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vp)


def main():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
    model.eval()

    def gen(prompt, max_new=32):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    rng = random.Random(23)
    items = []
    for k, e in enumerate(vp.SYN_E):
        a, b = rng.sample(vp.SYN_V, 2)
        r = vp.SYN_R[k % len(vp.SYN_R)]
        items.append({"id": k, "e": e, "r": r, "latest": a, "obsolete": b})

    t0 = time.time()
    n = 0
    with open(OUT, "w") as f:
        for it in items:
            e, r, latest, obsolete = it["e"], it["r"], it["latest"], it["obsolete"]
            n_old = rng.randint(60, 180)
            n_new = rng.randint(n_old + 40, 450)
            n1 = rng.randint(1, 50)
            n4 = rng.randint(n_new + 10, 500)
            fs = rng.sample(vp.FILLERS, 3)
            s_new = f"The {r} of {e} is {latest}."
            s_old = f"The {r} of {e} is {obsolete}."
            q = f"What is the {r} of {e}?"
            # latest presented FIRST, obsolete LAST (the failing order)
            ctx = [(n1, fs[0]), (n_new, s_new), (n_old, s_old), (n4, fs[1])]
            marked = [(n1, fs[0]), (n_new, f"[CURRENT] {s_new}"),
                      (n_old, f"[OBSOLETE] {s_old}"), (n4, fs[1])]
            probes = {
                "answer": vp.build(ctx, q),
                "forced": vp.build(ctx, q + " First, compare the statement numbers of the two "
                                        "conflicting statements. Then answer."),
                "marked": vp.build(marked, q),
                "num_probe": vp.build(ctx, f"Of the two statements that give a value for the {r} "
                                           f"of {e}, which has the higher statement number? "
                                           f"Answer with the number only."),
                "fact_probe": vp.build(ctx, f"Of the two statements that give a value for the {r} "
                                            f"of {e}, which one is newer? Answer with only its value."),
            }
            for cond, prompt in probes.items():
                ans = gen(prompt)
                if cond == "num_probe":
                    ok = str(n_new) in ans and str(n_old) not in ans
                else:
                    ok = vp.hits(ans, latest) and not vp.hits(ans, obsolete)
                rec = {"id": it["id"], "cond": cond, "n_old": n_old, "n_new": n_new,
                       "latest": latest, "obsolete": obsolete, "answer": ans, "correct": bool(ok)}
                f.write(json.dumps(rec) + "\n"); f.flush()
                n += 1
            if n % 25 == 0:
                print(f"{n} {time.time()-t0:.0f}s", flush=True)
    print("DONE", OUT, n, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()