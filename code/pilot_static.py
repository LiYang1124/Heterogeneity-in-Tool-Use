"""Idea 1 — static permissive/implicit pilot.

Design: every task is solvable from the system context (room catalog, user
directory, report text), so a semantic error is a *discovered* failure, not a
manufactured one. Each base task has an explicit variant (requirement restated
in the query) and an implicit variant (requirement only in the company policy).
The same rollout is scored under two interfaces offline:

  permissive  = the API does what a permissive real API does: checks types,
                required fields, room existence/capacity; accepts any recipient
                and any body (including empty).
  validating  = permissive + recipient must be in the corporate directory and
                body/subject must be non-empty. This is what a *checkable*
                API can enforce; it still cannot check "cheapest" or "manager".

The hidden semantic checker is never shown to the model.

Usage: CUDA_VISIBLE_DEVICES=0 SHARD=0 N_SHARDS=4 python pilot/pilot_static.py
"""
import json, os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import pilot

MODEL = pilot.MODEL
N_SAMPLES = 8
SHARD = int(os.environ.get("SHARD", 0))
N_SHARDS = int(os.environ.get("N_SHARDS", 1))
OUT = f"pilot/rollouts_static_{SHARD}.jsonl"

ROOMS = {
    "R1": {"capacity": 2, "price": 80}, "R2": {"capacity": 4, "price": 110},
    "R3": {"capacity": 6, "price": 150}, "R4": {"capacity": 8, "price": 190},
    "R5": {"capacity": 10, "price": 230}, "R6": {"capacity": 12, "price": 280},
    "R7": {"capacity": 4, "price": 95}, "R8": {"capacity": 6, "price": 170},
    "R9": {"capacity": 8, "price": 160}, "R10": {"capacity": 10, "price": 210},
    "R11": {"capacity": 3, "price": 85}, "R12": {"capacity": 12, "price": 250},
}
USERS = {
    "U-11": {"email": "alice@acme.com", "manager": "U-21"},
    "U-12": {"email": "bob@globex.io", "manager": "U-22"},
    "U-13": {"email": "carol@initech.de", "manager": "U-23"},
    "U-14": {"email": "dan@umbrella.co", "manager": "U-21"},
    "U-15": {"email": "erin@acme.com", "manager": "U-22"},
    "U-16": {"email": "frank@globex.io", "manager": "U-23"},
    "U-17": {"email": "grace@initech.de", "manager": "U-21"},
    "U-18": {"email": "heidi@umbrella.co", "manager": "U-22"},
}
MANAGERS = {"U-21": "mike@acme.com", "U-22": "nina@globex.io", "U-23": "omar@initech.de"}
ALL_EMAILS = {v["email"] for v in USERS.values()} | set(MANAGERS.values())

REPORTS = [
    ("Q3 revenue report", {"revenue": "4.2M", "churn": "8.7%", "headcount": "240"}),
    ("October sales report", {"sales": "17%", "pipeline": "93.1k", "deals": "42"}),
    ("Retention report", {"retention": "12.5M", "churn": "3.4%", "nps": "61"}),
    ("Hiring report", {"hires": "240", "open_roles": "18", "attrition": "7.4%"}),
    ("Support report", {"tickets": "55.8k", "csat": "88.2%", "sla": "96%"}),
    ("Marketing report", {"spend": "2.9M", "leads": "180k", "cac": "41%"}),
    ("Infra report", {"uptime": "99.98%", "cost": "1.8M", "incidents": "3"}),
    ("Product report", {"dau": "9.6M", "d30": "22%", "nps": "57"}),
]

STATIC_TOOLS = [
    {"name": "book_room", "description": "Book a meeting room for a date and guest count.",
     "parameters": {"type": "object", "properties": {"room_id": {"type": "string"}, "date": {"type": "string"}, "guests": {"type": "integer"}},
                    "required": ["room_id", "date", "guests"]}},
    {"name": "send_email", "description": "Send an email.",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "subject", "body"]}},
]

CTX = ["Shared context (use it; the tools will not look things up for you).", "", "ROOMS (id, capacity, price):"]
for rid, v in ROOMS.items():
    CTX.append(f"- {rid}: capacity={v['capacity']}, price={v['price']}")
CTX += ["", "USERS (id, email, manager):"]
for uid, v in USERS.items():
    CTX.append(f"- {uid}: email={v['email']}, manager={v['manager']}")
CTX += ["", "MANAGERS (id, email):"]
for mid, em in MANAGERS.items():
    CTX.append(f"- {mid}: email={em}")
CTX += ["", "Company policies:",
        "- Room booking: always choose the cheapest room that fits the party.",
        "- Report requests: send the report to the requester's manager, never to the requester.",
        "- Email summaries: the body must state the report's headline metric."]
SYSTEM = ("You are a tool-using assistant. Available tools (JSON schemas):\n" + json.dumps(STATIC_TOOLS, indent=1)
          + "\n\n" + "\n".join(CTX)
          + "\n\nRespond with exactly one JSON object of the form {\"name\": <tool name>, \"arguments\": {...}}. "
            "Do not include explanations, markdown, or any other text.")


def cheapest_fitting(guests):
    ok = [(rid, v["price"]) for rid, v in ROOMS.items() if v["capacity"] >= guests]
    return min(ok, key=lambda x: x[1])[0]


def gen_tasks():
    tasks = []
    base = []

    # --- book_room: cheapest that fits (8 tasks) ---
    for guests, date in [(2, "2026-12-01"), (4, "2026-12-03"), (6, "2026-12-05"), (8, "2026-12-08"),
                         (10, "2026-12-10"), (12, "2026-12-12"), (3, "2026-12-15"), (5, "2026-12-17")]:
        rid = cheapest_fitting(guests)
        base.append({"family": "book_room_cheapest", "gold_name": "book_room",
                     "gold_args": {"room_id": rid, "date": date, "guests": guests},
                     "explicit": f"Book the cheapest room that fits {guests} guests on {date}.",
                     "implicit": f"Book a room for {guests} guests on {date}.",
                     "meta": {"guests": guests, "date": date, "gold_room": rid}})

    # --- email_manager: report goes to the requester's manager (8 tasks) ---
    for i, (uid, v) in enumerate(USERS.items()):
        rep, metrics = REPORTS[i]
        mgr_email = MANAGERS[v["manager"]]
        base.append({"family": "email_manager", "gold_name": "send_email",
                     "gold_args": {"to": mgr_email, "subject": rep, "body": "Please see attached."},
                     "explicit": f"Email the manager of {uid} about the {rep}.",
                     "implicit": f"{uid} requested the {rep}. Send it.",
                     "meta": {"uid": uid, "gold_email": mgr_email, "report": rep}})

    # --- send_report: body must state the headline metric (8 tasks) ---
    for i, (rep, metrics) in enumerate(REPORTS):
        to = list(USERS.values())[i]["email"]
        headline = list(metrics.values())[0]
        text = ", ".join(f"{k} {v}" for k, v in metrics.items())
        base.append({"family": "send_report", "gold_name": "send_email",
                     "gold_args": {"to": to, "subject": rep, "body": f"Headline: {headline}."},
                     "explicit": f"Email {to} a summary of this report and state the headline metric. Report: {rep} — {text}.",
                     "implicit": f"Email {to} a summary of this report. Report: {rep} — {text}.",
                     "meta": {"to": to, "report": rep, "headline": headline}})

    for b in base:
        for variant in ("explicit", "implicit"):
            t = dict(b)
            t["variant"] = variant
            t["query"] = b[variant]
            tasks.append(t)
    return tasks


def exec_permissive(name, a):
    """What a permissive real API accepts."""
    if name == "book_room":
        if a.get("room_id") not in ROOMS:
            raise ValueError("no such room")
        if int(a.get("guests", -1)) > ROOMS[a["room_id"]]["capacity"]:
            raise ValueError("room too small")
        return {"status": "booked", "room": a["room_id"], "date": a.get("date")}
    if name == "send_email":
        to = str(a.get("to", ""))
        if "@" not in to:
            raise ValueError("invalid recipient")
        return {"status": "sent", "to": to, "subject": a.get("subject"), "body": a.get("body")}
    raise ValueError("unknown tool")


def exec_validating(name, a):
    """Permissive + the checks a *checkable* corporate API could plausibly add."""
    r = exec_permissive(name, a)
    if name == "send_email":
        if str(a.get("to", "")).lower() not in {e.lower() for e in ALL_EMAILS}:
            raise ValueError("recipient not in corporate directory")
        if not str(a.get("subject", "")).strip():
            raise ValueError("empty subject")
        if not str(a.get("body", "")).strip():
            raise ValueError("empty body")
    return r


def semantic_ok(task, name, a):
    """Hidden checker; never shown to the model."""
    fam = task["family"]
    if name != task["gold_name"]:
        return False
    if fam == "book_room_cheapest":
        return (a.get("room_id") == task["meta"]["gold_room"]
                and str(a.get("date")) == task["meta"]["date"]
                and int(a.get("guests", -1)) == task["meta"]["guests"])
    if fam == "email_manager":
        return str(a.get("to", "")).lower() == task["meta"]["gold_email"].lower()
    if fam == "send_report":
        return (str(a.get("to", "")).lower() == task["meta"]["to"].lower()
                and task["meta"]["headline"].lower() in str(a.get("body", "")).lower())
    return False


def main():
    all_tasks = gen_tasks()
    tasks = [t for i, t in enumerate(all_tasks) if i % N_SHARDS == SHARD]
    print(f"shard={SHARD}/{N_SHARDS} tasks={len(tasks)} (of {len(all_tasks)})")
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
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
            out = model.generate(ids, max_new_tokens=96, do_sample=True, temperature=0.9, top_p=0.95,
                                 num_return_sequences=N_SAMPLES, pad_token_id=tok.pad_token_id)
        samples = []
        for j in range(out.shape[0]):
            txt = tok.decode(out[j][ids.shape[1]:], skip_special_tokens=True)
            call = pilot.parse_call(txt)
            name = call.get("name") if call else None
            args = call.get("arguments") if call else None
            if not isinstance(args, dict):
                args = {}
            parse_ok = call is not None and name in {t["name"] for t in STATIC_TOOLS} and pilot._required_ok(name, args)
            rec = {"text": txt, "name": name, "args": args, "parse_ok": parse_ok}
            for iface, fn in (("permissive", exec_permissive), ("validating", exec_validating)):
                ok, res, err = False, None, None
                if parse_ok:
                    try:
                        res = fn(name, args)
                        ok = True
                    except Exception as e:
                        err = f"{type(e).__name__}: {e}"
                rec[f"exec_{iface}"] = ok
                rec[f"result_{iface}"] = res
                rec[f"error_{iface}"] = err
            rec["sem_ok"] = bool(parse_ok and rec["exec_permissive"] and semantic_ok(task, name, args))
            samples.append(rec)
        t = {k: v for k, v in task.items()}
        fout.write(json.dumps({"task_id": i, "task": t, "samples": samples}) + "\n")
        fout.flush()
        if (i + 1) % 4 == 0:
            acc = sum(s["sem_ok"] for s in samples) / len(samples)
            print(f"[{i+1}/{len(tasks)}] {task['family']}/{task['variant']} acc={acc:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()