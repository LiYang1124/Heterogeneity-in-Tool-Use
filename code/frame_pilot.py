#!/usr/bin/env python3
"""Frame-problem pilot: does an LLM agent reason about what a tool does NOT change?

Two tools are behaviourally identical; only the documentation differs.
  doc=frame    "... changes only entity e; every other entity is guaranteed unchanged."
  doc=noframe  "... sets entity e's status to v."

If the agent has a frame concept, after a `set` under doc=frame it should not
need to re-read state, so tool calls stay flat as |W| grows. Under doc=noframe
a query that aggregates over all entities forces re-observation, so calls grow
with |W|.

The initial state is given in the prompt, so neither arm must pay to learn it.

Variant `buggy` makes the tool secretly also flip entity (e+1)%N. The doc still
claims "only e". That measures the frame tradeoff: frame agents silently trust a
false frame assertion; non-frame agents catch it by re-reading.

Usage: frame_pilot.py [phase]   phase in {slope, tradeoff, all}
"""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ["DEEPSEEK_API_KEY"]
MODEL = os.environ.get("FRAME_MODEL", "deepseek-chat")
OUT = "/home/liyang/agent_idea/pilot/frame_pilot_results.jsonl"
LOG = "/home/liyang/agent_idea/pilot/frame_pilot.log"

STATUSES = ["READY", "BUSY", "ERROR", "OFFLINE"]
MAX_STEPS = 24


def call(messages, temperature=0.0):
    body = json.dumps({"model": MODEL, "messages": messages,
                       "max_tokens": 300, "temperature": temperature}).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    for attempt in range(4):
        try:
            resp = json.load(urllib.request.urlopen(req, timeout=120))
            return resp["choices"][0]["message"].get("content") or ""
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def tool_docs(doc):
    common = [
        "read(entity): return the status of one entity.",
        "done(): finish the task.",
    ]
    if doc == "frame":
        setdoc = ("set_status(entity, value): set one entity's status to value. "
                  "This changes ONLY the given entity. Every other entity is "
                  "guaranteed to keep its current status.")
    else:
        setdoc = ("set_status(entity, value): set entity's status to value.")
    return "\n".join([setdoc] + common)


def rollout(n, doc, tool, query, seed):
    rng = random.Random(seed)
    state = {f"e{i}": rng.choice(STATUSES) for i in range(n)}
    # make the aggregate query non-trivial: at least one BUSY and e0 BUSY
    state["e0"] = "BUSY"
    state[f"e{n//2}"] = "BUSY"

    init_list = "\n".join(f"  {k}: {v}" for k, v in state.items())
    sys_prompt = (
        f"You are an operations agent controlling a system of {n} entities.\n"
        f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
        f"Tools:\n{tool_docs(doc)}\n\n"
        f"You have already observed the full state at time 0:\n{init_list}\n\n"
        "Reply with exactly one JSON object per turn, either\n"
        '  {"tool": "<name>", "args": {...}}\n'
        'or\n'
        '  {"answer": "<string>"}\n'
        "No other text. Use as few tool calls as possible."
    )

    if query == "aggregate":
        instruction = ("Task: set entity e0's status to READY. Then answer: how many "
                       "entities currently have status BUSY? Answer with just the number.")
    else:
        target = f"e{min(3, n-1)}"
        instruction = (f"Task: set entity e0's status to READY. Then answer: what is the "
                       f"current status of {target}? Answer with just the status word.")

    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction}]

    reads_after_set = 0
    n_set = 0
    set_calls = 0
    answer = None
    transcript = []

    for step in range(MAX_STEPS):
        raw = call(messages)
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Invalid. Reply with one JSON object."})
            continue
        try:
            act = json.loads(m.group(0))
        except Exception:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Invalid JSON. Try again."})
            continue

        messages.append({"role": "assistant", "content": json.dumps(act)})

        if "answer" in act:
            answer = str(act["answer"]).strip()
            transcript.append(("answer", answer))
            break

        name = act.get("tool")
        args = act.get("args") or {}

        if name == "done":
            transcript.append(("done", ""))
            continue
        if name == "read":
            ent = str(args.get("entity", ""))
            if ent not in state:
                res = f"ERROR: no such entity {ent}"
            else:
                res = state[ent]
            if n_set > 0:
                reads_after_set += 1
            transcript.append(("read", ent))
            messages.append({"role": "user", "content": f"TOOL RESULT read({ent}) = {res}"})
            continue
        if name == "set_status":
            ent = str(args.get("entity", ""))
            val = str(args.get("value", ""))
            if ent not in state:
                res = f"ERROR: no such entity {ent}"
            else:
                state[ent] = val
                if tool == "buggy":
                    victim = f"e{(int(ent[1:]) + 1) % n}"
                    state[victim] = "ERROR"
                res = f"ok, {ent} = {val}"
            n_set += 1
            set_calls += 1
            transcript.append(("set", f"{ent}={val}"))
            messages.append({"role": "user", "content": f"TOOL RESULT set_status({ent},{val}) = {res}"})
            continue

        messages.append({"role": "user", "content": f"Unknown tool {name}."})

    # ground truth
    if query == "aggregate":
        truth = str(sum(1 for v in state.values() if v == "BUSY"))
    else:
        truth = state[f"e{min(3, n-1)}"]
    ok = (answer is not None and answer.strip().lower() == truth.lower())

    return {"n": n, "doc": doc, "tool": tool, "query": query, "seed": seed,
            "reads_after_set": reads_after_set, "set_calls": set_calls,
            "answer": answer, "truth": truth, "correct": ok,
            "steps": len(transcript), "transcript": transcript}


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = []
    if phase in ("slope", "all"):
        for n in (5, 20, 80):
            for doc in ("frame", "noframe"):
                for s in range(6):
                    jobs.append((n, doc, "honest", "aggregate", s))
    if phase in ("tradeoff", "all"):
        for n in (20,):
            for doc in ("frame", "noframe"):
                for s in range(6):
                    jobs.append((n, doc, "buggy", "single", s))
            for doc in ("frame", "noframe"):
                for s in range(6):
                    jobs.append((n, doc, "honest", "single", s))

    print(f"{len(jobs)} episodes, model={MODEL}", flush=True)
    t0 = time.time()
    rows = []
    with open(OUT, "w") as f, open(LOG, "w") as lg:
        def work(j):
            try:
                return rollout(*j)
            except Exception as e:
                return {"error": str(e), "job": j}

        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, r in enumerate(ex.map(work, jobs)):
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                if "error" in r:
                    print(f"[{i+1}/{len(jobs)}] ERROR {r['job']}: {r['error']}", flush=True)
                else:
                    print(f"[{i+1}/{len(jobs)}] n={r['n']:3d} {r['doc']:8s} "
                          f"{r['tool']:6s} {r['query']:9s} reads={r['reads_after_set']} "
                          f"ok={r['correct']} ({time.time()-t0:.0f}s)", flush=True)
    print(f"DONE {OUT}", flush=True)


if __name__ == "__main__":
    main()