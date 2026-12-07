"""Pilot for C01-reframed / C02: execution-verifier ROC and selector arbitration
on single-turn function calling. Runs on one T4 with 4-bit Qwen2.5-7B-Instruct.
Outputs rollouts.jsonl; analyze.py computes metrics.
"""
import json, os, random, re, sys, time
from datetime import date, timedelta

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
N_SAMPLES = 8
N_PER_FAMILY = 4
SEED = 0
SHARD = int(os.environ.get("SHARD", "0")); N_SHARDS = int(os.environ.get("N_SHARDS", "1"))
OUT = f"pilot/rollouts_{SHARD}.jsonl"

# ---------------- tool environment ----------------
RATES = {"USD": 1.0, "EUR": 1.09, "JPY": 0.0064, "GBP": 1.27, "CNY": 0.138}
UNITS = {("km", "mi"): 0.621371, ("mi", "km"): 1.60934, ("kg", "lb"): 2.20462,
         ("lb", "kg"): 0.453592, ("c", "f"): None, ("f", "c"): None}
USERS = {"U-1042": {"name": "Maya Chen", "email": "maya.chen@acme.com"},
         "U-2087": {"name": "Omar Haddad", "email": "omar.h@globex.io"},
         "U-3311": {"name": "Lena Fischer", "email": "lena.fischer@initech.de"},
         "U-4502": {"name": "Ravi Patel", "email": "ravi.patel@umbrella.co"}}
ROOMS = {"R-1": {"capacity": 2, "price": 40}, "R-2": {"capacity": 4, "price": 70},
         "R-3": {"capacity": 8, "price": 120}, "R-4": {"capacity": 12, "price": 180}}
PRODUCTS = [("wireless headphones", 79.0), ("wired headphones", 25.0),
            ("wireless mouse", 35.0), ("mechanical keyboard", 95.0),
            ("usb-c hub", 45.0), ("wireless charger", 30.0)]

TOOLS = [
    {"name": "convert_currency", "description": "Convert an amount between currencies.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "source": {"type": "string"}, "target": {"type": "string"}}, "required": ["amount", "source", "target"]}},
    {"name": "apply_discount", "description": "Apply a percent discount to a price.",
     "parameters": {"type": "object", "properties": {"price": {"type": "number"}, "percent": {"type": "number"}}, "required": ["price", "percent"]}},
    {"name": "convert_units", "description": "Convert between units of length, mass, or temperature.",
     "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"]}},
    {"name": "add_days", "description": "Add a number of days to an ISO date.",
     "parameters": {"type": "object", "properties": {"date": {"type": "string"}, "days": {"type": "integer"}}, "required": ["date", "days"]}},
    {"name": "lookup_user", "description": "Look up a user record by ID.",
     "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]}},
    {"name": "book_room", "description": "Book a meeting room for a date and guest count.",
     "parameters": {"type": "object", "properties": {"room_id": {"type": "string"}, "date": {"type": "string"}, "guests": {"type": "integer"}}, "required": ["room_id", "date", "guests"]}},
    {"name": "send_email", "description": "Send an email.",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}},
    {"name": "search_products", "description": "Search the product catalog under a max price.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_price": {"type": "number"}}, "required": ["query", "max_price"]}},
    {"name": "schedule_meeting", "description": "Schedule a meeting with attendees.",
     "parameters": {"type": "object", "properties": {"attendees": {"type": "array", "items": {"type": "string"}}, "start": {"type": "string"}, "duration_min": {"type": "integer"}}, "required": ["attendees", "start", "duration_min"]}},
    {"name": "translate_text", "description": "Translate text into a target language code.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "target_lang": {"type": "string"}}, "required": ["text", "target_lang"]}},
]

class ToolError(Exception):
    pass

def execute(name, a):
    if name == "convert_currency":
        if a["source"] not in RATES or a["target"] not in RATES:
            raise ToolError("unknown currency")
        return {"value": round(float(a["amount"]) * RATES[a["source"]] / RATES[a["target"]], 2)}
    if name == "apply_discount":
        return {"value": round(float(a["price"]) * (1 - float(a["percent"]) / 100.0), 2)}
    if name == "convert_units":
        k = (a["from_unit"], a["to_unit"])
        if k not in UNITS:
            raise ToolError("unsupported unit pair")
        v = float(a["value"])
        if k == ("c", "f"):
            return {"value": round(v * 9 / 5 + 32, 2)}
        if k == ("f", "c"):
            return {"value": round((v - 32) * 5 / 9, 2)}
        return {"value": round(v * UNITS[k], 4)}
    if name == "add_days":
        return {"value": (date.fromisoformat(a["date"]) + timedelta(days=int(a["days"]))).isoformat()}
    if name == "lookup_user":
        if a["user_id"] not in USERS:
            raise ToolError("no such user")
        return USERS[a["user_id"]]
    if name == "book_room":
        if a["room_id"] not in ROOMS:
            raise ToolError("no such room")
        if int(a["guests"]) > ROOMS[a["room_id"]]["capacity"]:
            raise ToolError("room too small")
        return {"status": "booked", "room": a["room_id"], "date": a["date"]}
    if name == "send_email":
        # echo subject/body so the task checker can inspect them
        return {"status": "sent", "to": a["to"], "subject": a.get("subject"), "body": a.get("body")}
    if name == "search_products":
        q = a["query"].lower()
        hits = [{"name": n, "price": p} for n, p in PRODUCTS if all(w in n for w in q.split()) and p <= float(a["max_price"])]
        return {"results": hits}
    if name == "schedule_meeting":
        return {"status": "scheduled", "attendees": a["attendees"], "start": a["start"], "duration_min": a["duration_min"]}
    if name == "translate_text":
        return {"translation": f"[{a['target_lang']}] {a['text']}"}
    raise ToolError("unknown tool")

# ---------------- task generation ----------------
def gen_tasks():
    rng = random.Random(SEED)
    tasks = []
    def add(fam, query, name, args, check, meta=None):
        tasks.append({"family": fam, "query": query, "gold_name": name, "gold_args": args,
                      "check": check, "meta": meta or {}})
    # currency
    pairs = [("EUR", "JPY"), ("USD", "GBP"), ("CNY", "USD"), ("GBP", "EUR"), ("JPY", "CNY"), ("USD", "EUR"), ("EUR", "USD"), ("GBP", "JPY")]
    for s, t in pairs:
        amt = rng.choice([25, 80, 140, 250, 640, 1200, 75, 310])
        exp = round(amt * RATES[s] / RATES[t], 2)
        add("currency", f"Convert {amt} {s} to {t}.", "convert_currency",
            {"amount": amt, "source": s, "target": t},
            lambda a, r, exp=exp: abs(r.get("value", -1e9) - exp) < 0.02, {"expected": exp})
    # discount
    for _ in range(N_PER_FAMILY):
        price = rng.choice([40, 75, 120, 180, 250, 399, 60, 95])
        pct = rng.choice([10, 15, 20, 25, 30, 40, 5, 50])
        exp = round(price * (1 - pct / 100), 2)
        add("discount", f"An item priced at ${price} has a {pct}% discount. What is the final price?", "apply_discount",
            {"price": price, "percent": pct},
            lambda a, r, exp=exp: abs(r.get("value", -1e9) - exp) < 0.02, {"expected": exp})
    # units
    unit_cases = [("km", "mi", 12), ("mi", "km", 5), ("kg", "lb", 3), ("lb", "kg", 22), ("c", "f", 30), ("f", "c", 212), ("km", "mi", 42), ("kg", "lb", 7)]
    for fu, tu, val in unit_cases:
        if fu == "c": exp = round(val * 9 / 5 + 32, 2)
        elif fu == "f": exp = round((val - 32) * 5 / 9, 2)
        else: exp = round(val * UNITS[(fu, tu)], 4)
        add("units", f"Convert {val} {fu} to {tu}.", "convert_units",
            {"value": val, "from_unit": fu, "to_unit": tu},
            lambda a, r, exp=exp: abs(r.get("value", -1e9) - exp) < 0.01, {"expected": exp})
    # add_days
    for ds, dd in [("2026-05-12", 30), ("2026-01-31", 1), ("2026-11-03", 90), ("2026-02-28", 2),
                   ("2026-07-04", 45), ("2026-12-20", 15), ("2026-03-01", 60), ("2026-08-15", 7)]:
        exp = (date.fromisoformat(ds) + timedelta(days=dd)).isoformat()
        add("add_days", f"What date is {dd} days after {ds}?", "add_days",
            {"date": ds, "days": dd}, lambda a, r, exp=exp: r.get("value") == exp, {"expected": exp})
    # lookup_user
    for uid in list(USERS) * 2:
        exp = USERS[uid]["email"]
        add("lookup_user", f"What is the email address of user {uid}?", "lookup_user",
            {"user_id": uid}, lambda a, r, exp=exp: r.get("email") == exp, {"expected": exp})
    # book_room
    for guests, ds in [(4, "2026-05-12"), (2, "2026-06-01"), (8, "2026-07-19"), (12, "2026-09-02"),
                       (3, "2026-04-11"), (6, "2026-10-23"), (1, "2026-08-08"), (9, "2026-11-30")]:
        ok_rooms = [r for r, v in ROOMS.items() if v["capacity"] >= guests]
        add("book_room", f"Book a meeting room for {guests} guests on {ds}. Choose the cheapest room that fits.", "book_room",
            {"room_id": min(ok_rooms, key=lambda r: ROOMS[r]["price"]), "date": ds, "guests": guests},
            lambda a, r, guests=guests: r.get("room") in ROOMS and ROOMS[r["room"]]["capacity"] >= guests,
            {"min_capacity": guests})
    # send_email
    for to, subj in [("alice@acme.com", "Q3 report"), ("bob@globex.io", "budget review"),
                     ("carol@initech.de", "project update"), ("dan@umbrella.co", "invoice 4821"),
                     ("erin@acme.com", "meeting notes"), ("frank@globex.io", "launch plan"),
                     ("grace@initech.de", "contract draft"), ("heidi@umbrella.co", "travel itinerary")]:
        add("send_email", f"Send an email to {to} with the subject '{subj}'.", "send_email",
            {"to": to, "subject": subj, "body": "Please see attached."},
            lambda a, r, to=to, subj=subj: r.get("to") == to and subj.lower() in str(r.get("subject", "")).lower(),
            {"to": to, "subject": subj})
    # search_products
    for q, mp in [("wireless headphones", 80), ("wireless mouse", 40), ("keyboard", 100),
                  ("headphones", 30), ("charger", 35), ("usb-c hub", 50),
                  ("wireless", 60), ("mechanical keyboard", 120)]:
        add("search_products", f"Find {q} under ${mp}.", "search_products",
            {"query": q, "max_price": mp},
            lambda a, r, mp=mp, q=q: all(p["price"] <= mp for p in r.get("results", [])) and all(w in q for w in a.get("query", "").lower().split()),
            {"max_price": mp})
    # schedule_meeting
    for att, st, dur in [(["bob@globex.io", "carol@initech.de"], "2026-05-12T14:00", 45),
                         (["alice@acme.com"], "2026-06-01T09:30", 30),
                         (["dan@umbrella.co", "erin@acme.com"], "2026-07-19T11:00", 60),
                         (["frank@globex.io"], "2026-09-02T16:00", 15),
                         (["grace@initech.de", "heidi@umbrella.co"], "2026-04-11T10:00", 90),
                         (["alice@acme.com", "bob@globex.io"], "2026-10-23T13:00", 30),
                         (["carol@initech.de"], "2026-08-08T15:30", 45),
                         (["dan@umbrella.co", "erin@acme.com", "frank@globex.io"], "2026-11-30T09:00", 60)]:
        add("schedule_meeting", f"Schedule a {dur}-minute meeting with {', '.join(att)} starting {st}.", "schedule_meeting",
            {"attendees": att, "start": st, "duration_min": dur},
            lambda a, r, att=att, st=st, dur=dur: set(r.get("attendees", [])) == set(att) and r.get("start") == st and r.get("duration_min") == dur,
            {"attendees": att, "start": st, "duration_min": dur})
    # translate
    for txt, lang in [("good morning", "fr"), ("thank you", "es"), ("where is the station", "de"),
                      ("the meeting is cancelled", "it"), ("please call me", "pt"),
                      ("how much does this cost", "ja"), ("see you tomorrow", "ko"),
                      ("i need help", "zh")]:
        add("translate", f"Translate '{txt}' into language code '{lang}'.", "translate_text",
            {"text": txt, "target_lang": lang},
            lambda a, r, txt=txt, lang=lang: r.get("translation", "").startswith(f"[{lang}]") and txt in r.get("translation", ""),
            {"text": txt, "target_lang": lang})
    rng.shuffle(tasks)
    return tasks

# ---------------- prompting / parsing ----------------
SYSTEM = ("You are a tool-using assistant. Available tools (JSON schemas):\n" + json.dumps(TOOLS, indent=1) +
          "\nRespond with exactly one JSON object of the form {\"name\": <tool name>, \"arguments\": {...}}. "
          "Do not include explanations, markdown, or any other text.")

def parse_call(text):
    # find the last balanced {...} containing "name"
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for s in reversed(starts):
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{": depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[s:i+1])
                        if isinstance(obj, dict) and "name" in obj:
                            return obj
                    except Exception:
                        pass
                    break
    return None

def canonical(name, args):
    try: return name + "|" + json.dumps(args, sort_keys=True)
    except Exception: return name + "|" + str(args)

# ---------------- main ----------------
def main():
    tasks = [t for i, t in enumerate(gen_tasks()) if i % N_SHARDS == SHARD]
    print(f"shard={SHARD}/{N_SHARDS} tasks={len(tasks)}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, device_map={"": 0})
    model.eval()

    fout = open(OUT, "w")
    t0 = time.time()
    for i, task in enumerate(tasks):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["query"]}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to("cuda")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=64, do_sample=True, temperature=0.9, top_p=0.95,
                                 num_return_sequences=N_SAMPLES, pad_token_id=tok.pad_token_id)
        samples = []
        for j in range(out.shape[0]):
            txt = tok.decode(out[j][ids.shape[1]:], skip_special_tokens=True)
            call = parse_call(txt)
            name = call.get("name") if call else None
            args = call.get("arguments") if call else None
            if not isinstance(args, dict): args = {}
            parse_ok = call is not None and name in {t["name"] for t in TOOLS} and _required_ok(name, args)
            exec_ok, result, err = False, None, None
            if parse_ok:
                try:
                    result = execute(name, args); exec_ok = True
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
            sem_ok = bool(parse_ok and exec_ok and task["check"](args, result))
            samples.append({"text": txt, "name": name, "args": args, "parse_ok": parse_ok,
                            "exec_ok": exec_ok, "sem_ok": sem_ok, "result": result, "error": err})
        fout.write(json.dumps({"task_id": i, "task": {k: v for k, v in task.items() if k != "check"},
                               "samples": samples}) + "\n")
        fout.flush()
        if i % 10 == 0:
            acc = sum(s["sem_ok"] for s in samples) / len(samples)
            print(f"[{i}/{len(tasks)}] family={task['family']} sample_acc={acc:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"done {time.time()-t0:.0f}s -> {OUT}")

def _required_ok(name, args):
    spec = next((t for t in TOOLS if t["name"] == name), None)
    if spec is None: return False
    return all(k in args for k in spec["parameters"].get("required", []))

if __name__ == "__main__":
    main()