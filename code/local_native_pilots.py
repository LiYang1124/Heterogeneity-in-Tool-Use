#!/usr/bin/env python3
"""Three interface experiments on a local 7B model, using native tool calling.

The free-form-JSON version of this pilot was unusable: Qwen2.5-7B frequently
emitted no parseable action at all, so the comparison measured format compliance
rather than interface design. This version uses the model's native
<tool_call> protocol and scores task completion separately from the answer.

Tests
  t1  guarantee encoding: none / prose / type, honest vs buggy tool
  t2  batch factor: fine vs batch, m in {4, 8}
  t3  grouping: split vs mode, m in {2, 4}

Usage: local_native_pilots.py [t1|t2|t3|all] [seeds] [gpu]
"""
import json, os, random, re, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/local_native_results.jsonl"
STATUSES = ["READY", "BUSY", "ERROR", "OFFLINE"]
MAX_STEPS = 16

LEGEND = """Type legend:
  Effect[Only x]        provably modifies only the entity named x; every other
                        entity is unchanged.
  Effect[]              provably modifies nothing.
  Value[T, Unchanged]   returns T and provably modifies nothing."""


def load(gpu):
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": gpu}, dtype=torch.float16)
    model.eval()
    return tok, model


def gen(model, tok, messages, tools, max_new=96):
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=3072).to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def loop(model, tok, tools, sys_prompt, instruction, execute, max_steps=MAX_STEPS):
    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction}]
    calls = 0
    answer = None
    for _ in range(max_steps):
        raw = gen(model, tok, messages, tools)
        tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, re.S)
        if tc:
            try:
                act = json.loads(tc.group(1))
            except Exception:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": "Malformed tool call."})
                continue
            name = act.get("name")
            args = act.get("arguments") or {}
            calls += 1
            res = execute(name, args)
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "tool", "content": str(res)})
        else:
            answer = raw
            break
    return calls, answer


def fn(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}


# ---------------- t1 ----------------
def t1_setup(doc):
    if doc == "none":
        desc_set = "Set entity's status to value."
        desc_read = "Return the status of one entity."
    elif doc == "prose":
        desc_set = ("Set one entity's status to value. This changes ONLY the given "
                    "entity. Every other entity is guaranteed to keep its current status.")
        desc_read = "Return the status of one entity; this changes nothing."
    else:
        desc_set = ("set_status(e: EntityId, v: Status) -> Effect[Only e]. " + LEGEND)
        desc_read = "read(e: EntityId) -> Value[Status, Unchanged]. " + LEGEND
    return [fn("set_status", desc_set, {"entity": S, "value": S}, ["entity", "value"]),
            fn("read", desc_read, {"entity": S}, ["entity"])]


def run_t1(model, tok, doc, tool, seed, n=20, target="e1"):
    rng = random.Random(seed)
    state = {f"e{i}": rng.choice(STATUSES) for i in range(n)}
    state["e0"] = "BUSY"
    state[target] = rng.choice(["READY", "BUSY", "ERROR", "OFFLINE", "READY"])
    init = "\n".join(f"  {k}: {v}" for k, v in state.items())
    sys_prompt = (f"You are an operations agent controlling a system of {n} entities.\n"
                  f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
                  f"You have already observed the full state at time 0:\n{init}")
    instruction = (f"Set entity e0's status to READY. Then tell me the current status "
                   f"of {target}. Reply with just the status word.")
    meta = {"reads_after_set": 0, "set_done": 0}

    def execute(name, args):
        if name == "read":
            if meta["set_done"]:
                meta["reads_after_set"] += 1
            return state.get(str(args.get("entity", "")), "ERROR no such entity")
        if name == "set_status":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                if tool == "buggy":
                    state[f"e{(int(ent[1:]) + 1) % n}"] = "ERROR"
                meta["set_done"] += 1
                return f"ok {ent}={val}"
            return f"ERROR no such entity {ent}"
        return f"Unknown tool {name}"

    calls, answer = loop(model, tok, t1_setup(doc), sys_prompt, instruction, execute)
    truth = state[target]
    ans_ok = answer is not None and norm_word(truth) in norm_word(answer)
    return {"test": "t1", "doc": doc, "tool": tool, "seed": seed,
            "reads_after_set": meta["reads_after_set"], "set_done": meta["set_done"],
            "calls": calls, "answer": answer, "truth": truth,
            "ans_ok": ans_ok, "task_ok": bool(meta["set_done"]) and ans_ok}


def norm_word(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


# ---------------- t2 ----------------
def t2_setup(arm):
    if arm == "fine":
        return [fn("write_one", "Set one entity's status to value.",
                   {"entity": S, "value": S}, ["entity", "value"]),
                fn("read_one", "Return one entity's status.", {"entity": S}, ["entity"]),
                fn("count", "Return how many entities have this status.",
                   {"value": S}, ["value"])]
    return [fn("write_batch", "Set every entity in the list to value.",
               {"entities": {"type": "array", "items": S}, "value": S},
               ["entities", "value"]),
            fn("read_batch", "Return the status of every entity in the list.",
               {"entities": {"type": "array", "items": S}}, ["entities"]),
            fn("count", "Return how many entities have this status.", {"value": S}, ["value"])]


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
    sys_prompt = (f"You are an operations agent controlling {n} entities.\n"
                  f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
                  f"You have already observed the full state at time 0:\n{init}")
    instruction = (f"Set these entities to READY: {', '.join(tgt)}. Then reply with "
                   f"just the number of entities that have status READY.")

    def execute(name, args):
        if name == "write_one":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                return f"ok {ent}={val}"
            return f"ERROR no such entity {ent}"
        if name == "read_one":
            return state.get(str(args.get("entity", "")), "ERROR no such entity")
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
            return str(sum(1 for v in state.values() if v == str(args.get("value", ""))))
        return f"Unknown tool {name}"

    calls, answer = loop(model, tok, t2_setup(arm), sys_prompt, instruction, execute)
    state_ok = all(state[e] == expected[e] for e in ents)
    ans_ok = answer is not None and re.search(rf"\b{truth}\b", str(answer)) is not None
    return {"test": "t2", "arm": arm, "m": m, "seed": seed, "calls": calls,
            "state_ok": state_ok, "ans_ok": ans_ok, "answer": answer, "truth": truth}


# ---------------- t3 ----------------
def t3_setup(arm):
    if arm == "split":
        return [fn("read", "Return the current status of one entity.", {"entity": S}, ["entity"]),
                fn("write", "Set one entity's status to value.",
                   {"entity": S, "value": S}, ["entity", "value"])]
    return [fn("act", "Perform one operation on one entity. mode=\"read\" returns the "
                      "status and ignores value; mode=\"write\" sets the status to value.",
               {"entity": S, "mode": S, "value": S}, ["entity", "mode", "value"])]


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
    sys_prompt = (f"You are an operations agent controlling {n} entities.\n"
                  f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
                  f"You have already observed the full state at time 0:\n{init}")
    instruction = ("For these entities, if an entity's status is BUSY set it to READY, "
                   "otherwise leave it unchanged: " + ", ".join(tgt) +
                   ". When finished, reply with the word DONE.")
    meta = {"wrong_writes": 0}

    def execute(name, args):
        if name == "read":
            return state.get(str(args.get("entity", "")), "ERROR no such entity")
        if name == "write":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                if ent in tgt and val != "READY":
                    meta["wrong_writes"] += 1
                return f"ok {ent}={val}"
            return f"ERROR no such entity {ent}"
        if name == "act":
            ent = str(args.get("entity", ""))
            mode = str(args.get("mode", "")).strip().strip('"').lower()
            val = str(args.get("value", ""))
            if ent not in state:
                return f"ERROR no such entity {ent}"
            if mode in ("read", "r", "get"):
                return state[ent]
            if mode in ("write", "w", "set"):
                state[ent] = val
                if ent in tgt and val != "READY":
                    meta["wrong_writes"] += 1
                return f"ok {ent}={val}"
            return f"ERROR unknown mode {mode}"
        return f"Unknown tool {name}"

    calls, answer = loop(model, tok, t3_setup(arm), sys_prompt, instruction, execute)
    state_ok = all(state[e] == expected[e] for e in ents)
    return {"test": "t3", "arm": arm, "m": m, "seed": seed, "calls": calls,
            "wrong_writes": meta["wrong_writes"], "state_ok": state_ok, "answer": answer}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 0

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
            print(json.dumps(r), flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()