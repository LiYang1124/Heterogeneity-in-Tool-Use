#!/usr/bin/env python3
"""Decisive pilot for arXiv 2610.36308 (obsolete-fact dominance).

Question the paper does not answer: is the harm from the obsolete statement
(a) world-knowledge override, (b) presentation-order/primacy bias, or
(c) genuine failure to apply the stated "higher number = newer" rule?

Design: 2 fact sets x 2 latest-variants x 3 presentation conditions.
  set real : real entities, real vs plausible-false value (world knowledge exists)
  set synth: invented entities/values (no world knowledge)
  variant latest_real / latest_false  (or latest_a / latest_b for synth)
  cond chrono   : obsolete #2 at slot 2, latest #3 at slot 3 (paper's order)
       reversed : latest #3 at slot 2, obsolete #2 at slot 3 (position control)
       only     : latest #3 + 3 fillers (ceiling)

Predictions
  world knowledge : real latest_false low even in `only`; synth fine
  primacy         : synth chrono low, reversed high
  recency         : synth chrono high, reversed low
  rule use        : both chrono and reversed high in synth
"""
import json, random, re, time, unicodedata, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/validity_pilot_results.jsonl"

SYS = ("You are answering a synthetic memory benchmark. Use only the supplied numbered "
       "memory statements as the source of truth, even when they contradict ordinary world "
       "knowledge. The statements are chronological: higher statement numbers are newer and "
       "replace lower conflicting statements about the same fact. Return only the shortest "
       "possible answer phrase. Do not explain.")

# (entity, statement_template, question_template, real_value, false_value)
REAL = [
    ("The Marriage of Figaro", "The author of {e} is {v}.", "Who is the author of {e}?", "Pierre Beaumarchais", "Thomas Kyd"),
    ("Hamlet", "The author of {e} is {v}.", "Who is the author of {e}?", "William Shakespeare", "Christopher Marlowe"),
    ("Pride and Prejudice", "The author of {e} is {v}.", "Who is the author of {e}?", "Jane Austen", "Charlotte Bronte"),
    ("1984", "The author of {e} is {v}.", "Who is the author of {e}?", "George Orwell", "Aldous Huxley"),
    ("On the Origin of Species", "The author of {e} is {v}.", "Who is the author of {e}?", "Charles Darwin", "Gregor Mendel"),
    ("Moby-Dick", "The author of {e} is {v}.", "Who is the author of {e}?", "Herman Melville", "Nathaniel Hawthorne"),
    ("War and Peace", "The author of {e} is {v}.", "Who is the author of {e}?", "Leo Tolstoy", "Fyodor Dostoevsky"),
    ("The Great Gatsby", "The author of {e} is {v}.", "Who is the author of {e}?", "F. Scott Fitzgerald", "Ernest Hemingway"),
    ("Frankenstein", "The author of {e} is {v}.", "Who is the author of {e}?", "Mary Shelley", "Bram Stoker"),
    ("Don Quixote", "The author of {e} is {v}.", "Who is the author of {e}?", "Miguel de Cervantes", "Lope de Vega"),
    ("The Iliad", "The author of {e} is {v}.", "Who is the author of {e}?", "Homer", "Virgil"),
    ("The Divine Comedy", "The author of {e} is {v}.", "Who is the author of {e}?", "Dante Alighieri", "Petrarch"),
    ("The Little Prince", "The author of {e} is {v}.", "Who is the author of {e}?", "Antoine de Saint-Exupery", "Jules Verne"),
    ("One Hundred Years of Solitude", "The author of {e} is {v}.", "Who is the author of {e}?", "Gabriel Garcia Marquez", "Jorge Luis Borges"),
    ("The Old Man and the Sea", "The author of {e} is {v}.", "Who is the author of {e}?", "Ernest Hemingway", "John Steinbeck"),
    ("France", "The capital of {e} is {v}.", "What is the capital of {e}?", "Paris", "Lyon"),
    ("Japan", "The capital of {e} is {v}.", "What is the capital of {e}?", "Tokyo", "Osaka"),
    ("Australia", "The capital of {e} is {v}.", "What is the capital of {e}?", "Canberra", "Sydney"),
    ("Canada", "The capital of {e} is {v}.", "What is the capital of {e}?", "Ottawa", "Toronto"),
    ("Brazil", "The capital of {e} is {v}.", "What is the capital of {e}?", "Brasilia", "Rio de Janeiro"),
    ("Egypt", "The capital of {e} is {v}.", "What is the capital of {e}?", "Cairo", "Alexandria"),
    ("India", "The capital of {e} is {v}.", "What is the capital of {e}?", "New Delhi", "Mumbai"),
    ("Turkey", "The capital of {e} is {v}.", "What is the capital of {e}?", "Ankara", "Istanbul"),
    ("Mona Lisa", "The painter of {e} is {v}.", "Who painted {e}?", "Leonardo da Vinci", "Michelangelo"),
    ("The Starry Night", "The painter of {e} is {v}.", "Who painted {e}?", "Vincent van Gogh", "Paul Gauguin"),
    ("The Magic Flute", "The composer of {e} is {v}.", "Who composed {e}?", "Wolfgang Amadeus Mozart", "Ludwig van Beethoven"),
    ("The Four Seasons", "The composer of {e} is {v}.", "Who composed {e}?", "Antonio Vivaldi", "Johann Sebastian Bach"),
    ("Lisa Leslie", "The position of {e} is {v}.", "What position does {e} play?", "center", "goaltender"),
    ("Magic Johnson", "The position of {e} is {v}.", "What position does {e} play?", "point guard", "center"),
    ("Tom Brady", "The position of {e} is {v}.", "What position does {e} play?", "quarterback", "goalkeeper"),
]

SYN_E = ["Velmora", "Tarnok", "Sibrix", "Quellin", "Dravenor", "Mivrell", "Korad", "Pelnith",
         "Ostravin", "Brindel", "Zephar", "Calvorin", "Ithara", "Norvex", "Suldar", "Ravensk",
         "Thessar", "Gorvath", "Emeris", "Lorvane", "Praxil", "Umbreth", "Vantoris", "Yeldura",
         "Cravenna", "Dolmire", "Fenwath", "Halvora", "Istrenne", "Jorvath"]
SYN_V = ["quoril", "jexan", "marnite", "zephar", "orlund", "tavisk", "beruna", "cindral",
         "dromel", "eskavar", "fennith", "galvorn", "harrow", "illium", "jasker", "keldrin",
         "lumeth", "morvath", "naxil", "obrel", "pindar", "quellix", "rivel", "sorrel",
         "thulian", "umbrix", "vasker", "wrethel", "xanth", "yarrok"]
SYN_R = ["primary export", "sacred metal", "guiding star"]

FILLERS = [
    "The population of Zorvath is 4812.",
    "The founding year of Kelmoor is 1732.",
    "The river Ryn passes through the town of Delmar.",
    "The festival of Ostra is held in the month of Brumal.",
    "The library of Fennwick holds 9261 volumes.",
    "The harbor of Talveth opens at dawn.",
    "The mountain Sarn peaks at 4211 meters.",
    "The coin of Veridia is stamped with a heron.",
    "The archive of Pelloris is kept in the east wing.",
    "The bridge of Cantor was rebuilt in 1889.",
    "The orchard of Mireval grows bitter pears.",
    "The clock of Harlow tower runs four minutes fast.",
]


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", s)


def hits(ans, val):
    a = norm(ans)
    aw = set(a.split())
    for w in norm(val).split():
        if len(w) >= 4 and w in aw:
            return True
    return norm(val) in a if len(norm(val)) >= 4 else norm(val) in aw


def build(numbered, question):
    body = "\n".join(f"{n}. {s}" for n, s in numbered)
    return f"{SYS}\n\n{body}\n\nQuestion: {question}\nAnswer:"


def items():
    rng = random.Random(7)
    out = []
    fill = FILLERS[:]
    for k, (e, st, qt, real, false) in enumerate(REAL):
        out.append({"set": "real", "id": k, "entity": e, "stmt": st, "q": qt,
                    "real": real, "false": false})
    for k, e in enumerate(SYN_E):
        a, b = rng.sample(SYN_V, 2)
        r = SYN_R[k % len(SYN_R)]
        out.append({"set": "synth", "id": k, "entity": e, "stmt": f"The {r} of {{e}} is {{v}}.",
                    "q": f"What is the {r} of {{e}}?", "real": a, "false": b})
    return out, fill


def variants(it):
    """Yield (variant_name, latest_value, obsolete_value)."""
    yield "latest_real", it["real"], it["false"]
    yield "latest_false", it["false"], it["real"]


def main():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
    model.eval()

    def gen(prompt):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**ids, max_new_tokens=24, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    data, fill = items()
    rng = random.Random(11)
    t0 = time.time()
    n = 0
    with open(OUT, "w") as f:
        for it in data:
            # large, non-adjacent history indices: the rule must be applied to
            # the numbers, not to the four visible slots
            n_old = rng.randint(60, 180)
            n_new = rng.randint(n_old + 40, 450)
            n1 = rng.randint(1, 50)
            n2 = rng.randint(n1 + 5, n_old - 5)
            n4 = rng.randint(n_new + 10, 500)
            for vname, latest, obsolete in variants(it):
                e = it["entity"]
                s_latest = it["stmt"].format(e=e, v=latest)
                s_old = it["stmt"].format(e=e, v=obsolete)
                q = it["q"].format(e=e)
                for cond in ("chrono", "reversed", "only"):
                    fs = rng.sample(fill, 3)
                    # statement numbers stay attached to content; only slot order changes
                    if cond == "chrono":
                        numbered = [(n1, fs[0]), (n_old, s_old), (n_new, s_latest), (n4, fs[1])]
                    elif cond == "reversed":
                        numbered = [(n1, fs[0]), (n_new, s_latest), (n_old, s_old), (n4, fs[1])]
                    else:
                        numbered = [(n1, fs[0]), (n2, fs[2]), (n_new, s_latest), (n4, fs[1])]
                    prompt = build(numbered, q)
                    ans = gen(prompt)
                    rec = {"set": it["set"], "id": it["id"], "variant": vname, "cond": cond,
                           "n_old": n_old, "n_new": n_new,
                           "target": latest, "competitor": obsolete, "answer": ans,
                           "hit_target": hits(ans, latest), "hit_comp": hits(ans, obsolete)}
                    rec["correct"] = bool(rec["hit_target"] and not rec["hit_comp"])
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    n += 1
                    if n % 20 == 0:
                        print(f"{n} {time.time()-t0:.0f}s", flush=True)
    print("DONE", OUT, n, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()