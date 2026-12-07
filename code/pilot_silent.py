"""Pilot 2: a SILENT interface. The tool accepts any body; the hidden semantic
check requires a specific figure in the body. Measures P(semantic error | exec ok).

Usage: CUDA_VISIBLE_DEVICES=0 python pilot/pilot_silent.py
"""
import json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import pilot

MODEL = pilot.MODEL
N_SAMPLES = 8
OUT = "pilot/rollouts_silent.jsonl"
FIG = ["4.2M", "17%", "93.1k", "12.5M", "8.7%", "240k", "3.14M", "61%",
       "55.8k", "2.9M", "7.4%", "180k", "9.6M", "41%", "1.8M", "88.2k"]
TO = ["alice@acme.com", "bob@globex.io", "carol@initech.de", "dan@umbrella.co",
      "erin@acme.com", "frank@globex.io", "grace@initech.de", "heidi@umbrella.co"] * 2


def gen_tasks():
    tasks = []
    for i, fig in enumerate(FIG):
        to = TO[i]
        q = f"Email {to} the latest numbers. The body must mention the figure {fig}."
        tasks.append({
            "family": "send_report_silent",
            "query": q,
            "gold_name": "send_email",
            "gold_args": {"to": to, "subject": "latest numbers", "body": f"The latest figure is {fig}."},
            "interface": "silent",
            "check": (lambda a, r, to=to, fig=fig: r.get("to") == to and fig.lower() in str(r.get("body", "")).lower()),
            "meta": {"to": to, "figure": fig},
        })
    return tasks


def main():
    tasks = gen_tasks()
    print(f"silent-interface tasks={len(tasks)}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, device_map={"": 0})
    model.eval()
    fout = open(OUT, "w")
    t0 = time.time()
    for i, task in enumerate(tasks):
        msgs = [{"role": "system", "content": pilot.SYSTEM}, {"role": "user", "content": task["query"]}]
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
            parse_ok = call is not None and name in {t["name"] for t in pilot.TOOLS} and pilot._required_ok(name, args)
            exec_ok, result, err = False, None, None
            if parse_ok:
                try:
                    result = pilot.execute(name, args)
                    exec_ok = True
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
            sem_ok = bool(parse_ok and exec_ok and task["check"](args, result))
            samples.append({"text": txt, "name": name, "args": args, "parse_ok": parse_ok,
                            "exec_ok": exec_ok, "sem_ok": sem_ok, "result": result, "error": err})
        fout.write(json.dumps({"task_id": i, "task": {k: v for k, v in task.items() if k != "check"},
                               "samples": samples}) + "\n")
        fout.flush()
        acc = sum(s["sem_ok"] for s in samples) / len(samples)
        print(f"[{i+1}/{len(tasks)}] fig={task['meta']['figure']} acc={acc:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()