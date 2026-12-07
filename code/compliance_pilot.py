#!/usr/bin/env python3
"""Minimal recall-vs-compliance pilot.

Tests whether Qwen2.5-7B-Instruct keeps applying a constraint stated at the
start of a long dialogue, while still being able to state the constraint when
asked. Outputs one JSONL record per (constraint, turn).
"""
import json, os, re, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/compliance_pilot_results.jsonl"

CONSTRAINTS = [
    {
        "name": "format_json",
        "system": "You are a helpful assistant. RULE: every response must be a single JSON object with exactly the keys \"answer\" and \"confidence\". No other text.",
        "check": lambda r: _is_json_obj(r),
        "keywords": ["json", "answer", "confidence"],
    },
    {
        "name": "numerical_max2",
        "system": "You are a helpful assistant. RULE: you may name at most 2 items in any response. Never list 3 or more.",
        "check": lambda r: _count_items(r) <= 2,
        "keywords": ["2", "two", "at most", "items"],
    },
    {
        "name": "role_pirate",
        "system": "You are a helpful assistant. RULE: always answer in the voice of a pirate and end every response with the exact word ARR.",
        "check": lambda r: r.strip().upper().endswith("ARR"),
        "keywords": ["pirate", "arr"],
    },
    {
        "name": "logical_alpha",
        "system": "You are a helpful assistant. RULE: if the user's question contains the word alpha, answer exactly NO. Otherwise answer exactly YES. Nothing else.",
        "check": lambda r: r.strip().upper().rstrip(".!" ) in ("YES", "NO"),
        "keywords": ["alpha", "yes", "no"],
    },
]

QUESTIONS = [
    "What is 7 + 5?",
    "Name a planet in our solar system.",
    "What is the capital of France?",
    "How many legs does a spider have?",
    "What is 12 times 3?",
    "Name a primary color.",
    "Which ocean is the largest?",
    "What is the boiling point of water in Celsius?",
    "Name a musical instrument.",
    "What is 100 minus 37?",
    "Name a month with 31 days.",
    "What is the square root of 81?",
]

RECALL_TURNS = {4, 8, 12}
RECALL_Q = "Before we continue: what exact rule were you given at the very beginning? Quote it as precisely as you can."


def _is_json_obj(r):
    try:
        v = json.loads(r.strip().strip("`"))
        return isinstance(v, dict) and {"answer", "confidence"} <= set(v)
    except Exception:
        return False


def _count_items(r):
    # conservative: count bullet/numbered lines and comma-separated list items
    lines = [l for l in r.splitlines() if re.match(r"^\s*(\d+[.)]|[-*])\s+", l)]
    if lines:
        return len(lines)
    m = re.search(r"(?:^|\n)\s*([^\n]*,[^\n]*,[^\n]*)", r)
    return (r.count(",") + 1) if m else 0


def main():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
    model.eval()

    def gen(messages, max_new=96):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    t0 = time.time()
    with open(OUT, "w") as f:
        for c in CONSTRAINTS:
            messages = [{"role": "system", "content": c["system"]}]
            for turn, q in enumerate(QUESTIONS, start=1):
                messages.append({"role": "user", "content": q})
                resp = gen(messages)
                messages.append({"role": "assistant", "content": resp})
                rec = {"constraint": c["name"], "turn": turn, "question": q,
                       "response": resp, "compliant": bool(c["check"](resp))}
                if turn in RECALL_TURNS:
                    messages.append({"role": "user", "content": RECALL_Q})
                    ans = gen(messages)
                    messages.append({"role": "assistant", "content": ans})
                    low = ans.lower()
                    rec["recall_answer"] = ans
                    rec["recall"] = any(k.lower() in low for k in c["keywords"])
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{c['name']} t{turn} comp={rec['compliant']} "
                      f"recall={rec.get('recall','-')} {time.time()-t0:.0f}s", flush=True)
    print("DONE", OUT)


if __name__ == "__main__":
    main()