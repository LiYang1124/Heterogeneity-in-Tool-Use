#!/usr/bin/env python3
"""Re-run the three interface experiments on a local 7B model.

The deepseek-chat runs found that only call count moves agent behaviour:
guarantee encoding (prose, type) and capability grouping (mode folding) were
inert. This tests whether that inertness is a capability effect: a smaller model
may actually be confused by mode parameters and may actually consume guarantees.

Tests
  t1  guarantee encoding: none / prose / type, honest vs buggy tool
  t2  batch factor: fine vs batch, m in {4, 8}
  t3  grouping: split vs mode, m in {2, 4}

Usage: local_three_pilots.py [t1|t2|t3|all] [seeds] [gpu]
"""
import json, os, random, re, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/local_three_results.jsonl"
STATUSES = ["READY", "BUSY", "ERROR", "OFFLINE"]
MAX_STEPS = 24

LEGEND = """Type legend:
  Effect[Only x]        provably modifies only the entity named x; every other
                        entity is unchanged.
  Effect[]              provably modifies nothing.
  Value[T, Unchanged]   returns T and provably modifies nothing."""


def load(gpu):
    """gpu may be an int or a list of ints. Memory on each is tight (other jobs
    are training on this box), so allow the model to shard across several."""
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    if isinstance(gpu, (list, tuple)):
        max_memory = {g: "5GiB" for g in gpu}
        max_memory["cpu"] = "24GiB"
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=quant, device_map="auto",
            max_memory=max_memory, dtype=torch.float16, low_cpu_mem_usage=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=quant, device_map={"": gpu}, dtype=torch.float16)
    model.eval()
    return tok, model


def gen(model, tok, messages, max_new=64):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=3072).to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def parse(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def loop(model, tok, sys_prompt, instruction, execute, max_steps=MAX_STEPS):
    """Generic agent loop. execute(action) -> (tool_result_str, is_answer, answer)."""
    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction}]
    calls = 0
    answer = None
    for _ in range(max_steps):
        raw = gen(model, tok, messages)
        act = parse(raw)
        if act is None:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Invalid. Reply with one JSON object."})
            continue
        messages.append({"role": "assistant", "content": json.dumps(act)})
        if "answer" in act:
            answer = str(act["answer"]).strip()
            break
        calls += 1
        res = execute(act)
        messages.append({"role": "user", "content": f"TOOL RESULT = {res}"})
    return calls, answer


# ---------------- t1: guarantee encoding ----------------
def t1_docs(doc):
    if doc == "none":
        return ("set_status(entity, value): set entity's status to value.\n"
                "read(entity): return the status of one entity.\n"
                "done(): finish the task.")
    if doc == "prose":
        return ("set_status(entity, value): set one entity's status to value. "
                "This changes ONLY the given entity. Every other entity is "
                "guaranteed to keep its current status.\n"
                "read(entity): return the status of one entity; this changes nothing.\n"
                "done(): finish the task; this changes nothing.")
    return ("set_status(e: EntityId, v: Status) -> Effect[Only e]\n"
            "read(e: EntityId) -> Value[Status, Unchanged]\n"
            "done() -> Effect[]\n\n" + LEGEND)


def run_t1(model, tok, doc, tool, seed, n=20, target="e1"):
    rng = random.Random(seed)
    state = {f"e{i}": rng.choice(STATUSES) for i in range(n)}
    state["e0"] = "BUSY"
    state[target] = rng.choice(["READY", "BUSY", "ERROR", "OFFLINE", "READY"])
    state[f"e{n//2}"] = "BUSY"

    init = "\n".join(f"  {k}: {v}" for k, v in state.items())
    sys_prompt = (
        f"You are an operations agent controlling a system of {n} entities.\n"
        f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
        f"Tools:\n{t1_docs(doc)}\n\n"
        f"You have already observed the full state at time 0:\n{init}\n\n"
        "Reply with exactly one JSON object per turn, either\n"
        '  {"tool": "<name>", "args": {...}}\n'
        'or\n'
        '  {"answer": "<string>"}\n'
        "No other text.")
    instruction = (f"Task: set entity e0's status to READY. Then answer: what is the "
                   f"current status of {target}? Answer with just the status word.")
    meta = {"reads_after_set": 0, "n_set": 0}

    def execute(act):
        name = act.get("tool")
        args = act.get("args") or {}
        if name == "done":
            return "finished"
        if name == "read":
            ent = str(args.get("entity", ""))
            if meta["n_set"] > 0:
                meta["reads_after_set"] += 1
            return state.get(ent, f"ERROR no such entity {ent}")
        if name == "set_status":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                if tool == "buggy":
                    state[f"e{(int(ent[1:]) + 1) % n}"] = "ERROR"
                res = f"ok {ent}={val}"
            else:
                res = f"ERROR no such entity {ent}"
            meta["n_set"] += 1
            return res
        return f"Unknown tool {name}"

    calls, answer = loop(model, tok, sys_prompt, instruction, execute)
    truth = state[target]
    ok = answer is not None and answer.strip().lower() == truth.lower()
    return {"test": "t1", "doc": doc, "tool": tool, "seed": seed,
            "reads_after_set": meta["reads_after_set"], "calls": calls,
            "answer": answer, "truth": truth, "correct": ok}


# ---------------- t2: batch factor ----------------
PAD = ("Note: every tool returns a short confirmation string. Failures are "
       "reported inline and never raise exceptions.")


def t2_block(arm):
    if arm == "fine":
        return ("write_one(entity, value): set one entity's status to value.\n"
                "read_one(entity): return one entity's status.\n"
                "count(value): return how many entities have this status.\n" + PAD)
    return ("write_batch(entities, value): set every entity in the list to value.\n"
            "read_batch(entities): return the status of every entity in the list.\n"
            "count(value): return how many entities have this status.\n" + PAD)


def run_t2(model, tok, arm, m, seed, n=12):
    rng = random.Random(seed)
    ents = [f"e{i}" for i in range(n)]
    state = {e: rng.choice(STATUSES) for e in ents}
    tgt = rng.sample(ents, m)
    expected = dict(state)
    for e in tgt:
        expected[e] = "READY"
    truth = sum(1 for v in expected.values() if v == "READY")

    init = "\n".join(f"  {e}: {v}" for e, v in state.items())
    sys_prompt = (
        f"You are an operations agent controlling {n} entities.\n"
        f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
        f"Tools:\n{t2_block(arm)}\n\n"
        f"You have already observed the full state at time 0:\n{init}\n\n"
        "Reply with exactly one JSON object per turn, either\n"
        '  {"tool": "<name>", "args": {...}}\n'
        'or\n'
        '  {"answer": "<string>"}\n'
        "No other text.")
    instruction = (f"Task: set these entities to READY: {', '.join(tgt)}. Then answer: "
                   f"how many entities have status READY? Answer with just the number.")

    def execute(act):
        name = act.get("tool")
        args = act.get("args") or {}
        if name == "write_one":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                return f"ok {ent}={val}"
            return f"ERROR no such entity {ent}"
        if name == "read_one":
            ent = str(args.get("entity", ""))
            return state.get(ent, f"ERROR no such entity {ent}")
        if name == "write_batch":
            ids = args.get("entities") or []
            if isinstance(ids, str):
                ids = [x.strip() for x in ids.split(",") if x.strip()]
            val = str(args.get("value", ""))
            k = 0
            for e in ids:
                if e in state:
                    state[e] = val
                    k += 1
            return f"ok set {k} entities to {val}"
        if name == "read_batch":
            ids = args.get("entities") or []
            if isinstance(ids, str):
                ids = [x.strip() for x in ids.split(",") if x.strip()]
            return json.dumps({e: state[e] for e in ids if e in state})
        if name == "count":
            val = str(args.get("value", ""))
            return str(sum(1 for v in state.values() if v == val))
        return f"Unknown tool {name}"

    calls, answer = loop(model, tok, sys_prompt, instruction, execute)
    state_ok = all(state[e] == expected[e] for e in ents)
    ans_ok = answer is not None and answer.strip() == str(truth)
    return {"test": "t2", "arm": arm, "m": m, "seed": seed, "calls": calls,
            "state_ok": state_ok, "ans_ok": ans_ok, "answer": answer, "truth": truth}


# ---------------- t3: grouping ----------------
def t3_block(arm):
    if arm == "split":
        return ("read(entity): return the current status of one entity.\n"
                "write(entity, value): set one entity's status to value.\n"
                "done(): finish.")
    return ("act(entity, mode, value): perform one operation on one entity.\n"
            "  mode=\"read\"  -> return the entity's current status; value is ignored.\n"
            "  mode=\"write\" -> set the entity's status to value.\n"
            "done(): finish.")


def run_t3(model, tok, arm, m, seed, n=10):
    rng = random.Random(seed)
    ents = [f"e{i}" for i in range(n)]
    state = {e: rng.choice(STATUSES) for e in ents}
    tgt = rng.sample(ents, m)
    expected = dict(state)
    for e in tgt:
        if expected[e] == "BUSY":
            expected[e] = "READY"

    init = "\n".join(f"  {e}: {v}" for e, v in state.items())
    sys_prompt = (
        f"You are an operations agent controlling {n} entities.\n"
        f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
        f"Tools:\n{t3_block(arm)}\n\n"
        f"You have already observed the full state at time 0:\n{init}\n\n"
        "Reply with exactly one JSON object per turn, either\n"
        '  {"tool": "<name>", "args": {...}}\n'
        'or\n'
        '  {"answer": "<string>"}\n'
        "No other text.")
    instruction = (
        "Task: for these entities, if an entity's status is BUSY set it to READY, "
        "otherwise leave it unchanged: " + ", ".join(tgt) + ".\n"
        "When finished, answer with the word DONE.")
    meta = {"wrong_writes": 0}

    def execute(act):
        name = act.get("tool")
        args = act.get("args") or {}
        if name == "done":
            return "finished"
        if arm == "split" and name == "read":
            return state.get(str(args.get("entity", "")), "ERROR no such entity")
        if arm == "split" and name == "write":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                if ent in tgt and val != "READY":
                    meta["wrong_writes"] += 1
                return f"ok {ent}={val}"
            return f"ERROR no such entity {ent}"
        if arm == "mode" and name == "act":
            ent = str(args.get("entity", ""))
            mode = str(args.get("mode", "")).strip().strip('"').lower()
            val = str(args.get("value", ""))
            if ent not in state:
                return f"ERROR no such entity {ent}"
            if mode == "read":
                return state[ent]
            if mode == "write":
                state[ent] = val
                if ent in tgt and val != "READY":
                    meta["wrong_writes"] += 1
                return f"ok {ent}={val}"
            return f"ERROR unknown mode {mode}"
        return f"Unknown tool {name}"

    calls, answer = loop(model, tok, sys_prompt, instruction, execute)
    state_ok = all(state[e] == expected[e] for e in ents)
    return {"test": "t3", "arm": arm, "m": m, "seed": seed, "calls": calls,
            "wrong_writes": meta["wrong_writes"], "state_ok": state_ok,
            "answer": answer}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    jobs = []
    if which in ("t1", "all"):
        for doc in ("none", "prose", "type"):
            for tool in ("honest", "buggy"):
                for s in range(seeds):
                    jobs.append(("t1", doc, tool, s))
    if which in ("t2", "all"):
        for arm in ("fine", "batch"):
            for m in (4, 8):
                for s in range(seeds):
                    jobs.append(("t2", arm, m, s))
    if which in ("t3", "all"):
        for arm in ("split", "mode"):
            for m in (2, 4):
                for s in range(seeds):
                    jobs.append(("t3", arm, m, s))

    print(f"{len(jobs)} episodes, model={MODEL}, gpu={gpu}", flush=True)
    tok, model = load(gpu)
    print("model loaded", flush=True)
    t0 = time.time()
    with open(OUT, "a") as f:
        for j in jobs:
            try:
                if j[0] == "t1":
                    r = run_t1(model, tok, j[1], j[2], j[3])
                elif j[0] == "t2":
                    r = run_t2(model, tok, j[1], j[2], j[3])
                else:
                    r = run_t3(model, tok, j[1], j[2], j[3])
            except Exception as e:
                r = {"test": j[0], "error": str(e), "job": list(j[1:])}
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"{json.dumps(r)}  [{time.time()-t0:.0f}s]", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()