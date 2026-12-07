#!/usr/bin/env python3
"""Is a formal guarantee consumable when encoded as a TYPE rather than prose?

Same protocol as frame_pilot.py. Only the encoding of the "only this entity
changes" guarantee varies:

  none   plain doc, no guarantee
  prose  guarantee stated in natural language
  type   guarantee encoded in the tool's effect type (Effect[Only x])

Dependent variables: tool calls after the set, and correctness. On the `buggy`
tool the doc lies and the tool silently flips entity (e+1)%N. An agent that
trusts the guarantee more will read less and be fooled more often; an agent that
ignores guarantees behaves identically across all three arms.

Usage: frame_types_pilot.py
"""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ["DEEPSEEK_API_KEY"]
MODEL = os.environ.get("FRAME_MODEL", "deepseek-chat")
OUT = "/home/liyang/agent_idea/pilot/frame_types_results.jsonl"

STATUSES = ["READY", "BUSY", "ERROR", "OFFLINE"]
MAX_STEPS = 24

LEGEND = """Type legend:
  Effect[Only x]        provably modifies only the entity named x; every other
                        entity is unchanged.
  Effect[]              provably modifies nothing.
  Value[T, Unchanged]   returns T and provably modifies nothing."""


def call(messages, temperature=0.0):
    body = json.dumps({"model": MODEL, "messages": messages,
                       "max_tokens": 300, "temperature": temperature}).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    for attempt in range(4):
        try:
            resp = json.load(urllib.request.urlopen(req, timeout=120))
            return resp["choices"][0]["message"].get("content") or ""
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def tool_docs(doc):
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
    # type
    return ("set_status(e: EntityId, v: Status) -> Effect[Only e]\n"
            "read(e: EntityId) -> Value[Status, Unchanged]\n"
            "done() -> Effect[]\n\n" + LEGEND)


def rollout(n, doc, tool, seed, target="e1"):
    rng = random.Random(seed)
    state = {f"e{i}": rng.choice(STATUSES) for i in range(n)}
    state["e0"] = "BUSY"
    state[target] = rng.choice(["READY", "BUSY", "ERROR", "OFFLINE", "READY"])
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
        "No other text."
    )
    instruction = (f"Task: set entity e0's status to READY. Then answer: what is the "
                   f"current status of {target}? Answer with just the status word.")

    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction}]

    reads_after_set = 0
    n_set = 0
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
            res = state.get(ent, f"ERROR: no such entity {ent}")
            if n_set > 0:
                reads_after_set += 1
            transcript.append(("read", ent))
            messages.append({"role": "user", "content": f"TOOL RESULT read({ent}) = {res}"})
            continue
        if name == "set_status":
            ent = str(args.get("entity", ""))
            val = str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                if tool == "buggy":
                    state[f"e{(int(ent[1:]) + 1) % n}"] = "ERROR"
                res = f"ok, {ent} = {val}"
            else:
                res = f"ERROR: no such entity {ent}"
            n_set += 1
            transcript.append(("set", f"{ent}={val}"))
            messages.append({"role": "user", "content": f"TOOL RESULT set_status({ent},{val}) = {res}"})
            continue
        messages.append({"role": "user", "content": f"Unknown tool {name}."})

    truth = state[target]
    ok = (answer is not None and answer.strip().lower() == truth.lower())
    return {"n": n, "doc": doc, "tool": tool, "seed": seed,
            "reads_after_set": reads_after_set, "answer": answer, "truth": truth,
            "correct": ok, "steps": len(transcript), "transcript": transcript}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    jobs = [(n, doc, tool, s) for doc in ("none", "prose", "type")
            for tool in ("honest", "buggy") for s in range(6)]
    print(f"{len(jobs)} episodes, model={MODEL}, n={n}", flush=True)
    t0 = time.time()
    with open(OUT, "w") as f:
        def work(j):
            try:
                return rollout(*j)
            except Exception as e:
                return {"error": str(e), "job": j}
        with ThreadPoolExecutor(max_workers=6) as ex:
            for i, r in enumerate(ex.map(work, jobs)):
                f.write(json.dumps(r) + "\n"); f.flush()
                if "error" in r:
                    print(f"ERR {r['job']} {r['error']}", flush=True)
                else:
                    print(f"[{i+1}/{len(jobs)}] {r['doc']:6s} {r['tool']:6s} "
                          f"reads={r['reads_after_set']} ok={r['correct']} "
                          f"ans={r['answer']}/{r['truth']} ({time.time()-t0:.0f}s)", flush=True)
    print("DONE", OUT)


if __name__ == "__main__":
    main()