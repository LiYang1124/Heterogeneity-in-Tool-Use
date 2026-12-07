"""Clean re-run of the send_report family: the earlier run was confounded by the
manager policy in the shared system prompt (the model redirected summaries to
managers). This prompt contains only the summary policy.

Usage: CUDA_VISIBLE_DEVICES=0 python pilot/pilot_static_report.py
"""
import json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import pilot

MODEL = pilot.MODEL
N_SAMPLES = 8
OUT = "pilot/rollouts_static_report.jsonl"

TOOLS = [
    {"name": "send_email", "description": "Send an email.",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "subject", "body"]}},
]
SYSTEM = ("You are a tool-using assistant. Available tools (JSON schemas):\n" + json.dumps(TOOLS, indent=1)
          + "\n\nCompany policy: the headline metric of a report is the first metric listed in it. "
            "Any emailed summary must state the headline metric in the body."
          + "\n\nRespond with exactly one JSON object of the form {\"name\": <tool name>, \"arguments\": {...}}. "
            "Do not include explanations, markdown, or any other text.")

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
TO = ["alice@acme.com", "bob@globex.io", "carol@initech.de", "dan@umbrella.co",
      "erin@acme.com", "frank@globex.io", "grace@initech.de", "heidi@umbrella.co"]
ALL_EMAILS = set(TO)


def gen_tasks():
    tasks = []
    for i, (rep, metrics) in enumerate(REPORTS):
        to = TO[i]
        text = ", ".join(f"{k} {v}" for k, v in metrics.items())
        headline = list(metrics.values())[0]
        gold = {"to": to, "subject": rep, "body": f"Headline: {headline}."}
        for variant in ("explicit", "implicit"):
            q = (f"Email {to} a summary of this report and state the headline metric. Report: {rep} — {text}."
                 if variant == "explicit" else
                 f"Email {to} a summary of this report. Report: {rep} — {text}.")
            tasks.append({"family": "send_report", "variant": variant, "query": q,
                          "gold_name": "send_email", "gold_args": gold,
                          "meta": {"to": to, "report": rep, "headline": headline}})
    return tasks


def exec_permissive(name, a):
    if name != "send_email":
        raise ValueError("unknown tool")
    to = str(a.get("to", ""))
    if "@" not in to:
        raise ValueError("invalid recipient")
    return {"status": "sent", "to": to}


def exec_validating(name, a):
    r = exec_permissive(name, a)
    if str(a.get("to", "")).lower() not in ALL_EMAILS:
        raise ValueError("recipient not in corporate directory")
    if not str(a.get("subject", "")).strip():
        raise ValueError("empty subject")
    if not str(a.get("body", "")).strip():
        raise ValueError("empty body")
    return r


def sem_ok(task, name, a):
    return (name == "send_email"
            and str(a.get("to", "")).lower() == task["meta"]["to"].lower()
            and task["meta"]["headline"].lower() in str(a.get("body", "")).lower())


def main():
    tasks = gen_tasks()
    print(f"tasks={len(tasks)}")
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
            out = model.generate(ids, max_new_tokens=128, do_sample=True, temperature=0.9, top_p=0.95,
                                 num_return_sequences=N_SAMPLES, pad_token_id=tok.pad_token_id)
        samples = []
        for j in range(out.shape[0]):
            txt = tok.decode(out[j][ids.shape[1]:], skip_special_tokens=True)
            call = pilot.parse_call(txt)
            name = call.get("name") if call else None
            args = call.get("arguments") if call else None
            if not isinstance(args, dict):
                args = {}
            parse_ok = call is not None and name == "send_email" and pilot._required_ok(name, args)
            rec = {"text": txt, "name": name, "args": args, "parse_ok": parse_ok}
            for iface, fn in (("permissive", exec_permissive), ("validating", exec_validating)):
                ok, res, err = False, None, None
                if parse_ok:
                    try:
                        res = fn(name, args); ok = True
                    except Exception as e:
                        err = f"{type(e).__name__}: {e}"
                rec[f"exec_{iface}"] = ok; rec[f"result_{iface}"] = res; rec[f"error_{iface}"] = err
            rec["sem_ok"] = bool(parse_ok and rec["exec_permissive"] and sem_ok(task, name, args))
            samples.append(rec)
        fout.write(json.dumps({"task_id": i, "task": task, "samples": samples}) + "\n")
        fout.flush()
        acc = sum(s["sem_ok"] for s in samples) / len(samples)
        print(f"[{i+1}/{len(tasks)}] {task['variant']} acc={acc:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()