#!/usr/bin/env python3
"""Does tool grouping produce an effect that is NOT just call count?

Two capability-complete tool sets. Same capabilities, same call count on every
task. The only difference is how the capabilities are factored:

  split  read(entity) / write(entity, value)        -> 2 tools, no mode decision
  mode   act(entity, mode, value)                   -> 1 tool, mode in {read,write}

Task: for each named entity, if its status is BUSY set it to READY, else leave
it alone. Every entity needs one read and (conditionally) one write, so both
arms make the same number of calls. The dependent variable is therefore not
call count but selection error: does folding two capabilities into one
mode-parameterised tool make the agent act wrongly?

If grouping is a real lever, `mode` should fail more. If the granularity channel
is arithmetic only, the arms should be indistinguishable.

Usage: grouping_pilot.py [m_list] [seeds]
"""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ["DEEPSEEK_API_KEY"]
MODEL = os.environ.get("FRAME_MODEL", "deepseek-chat")
OUT = "/home/liyang/agent_idea/pilot/grouping_results.jsonl"

STATUSES = ["READY", "BUSY", "ERROR", "OFFLINE"]
N_ENT = 10
MAX_STEPS = 40


def call(messages, temperature=0.0):
    body = json.dumps({"model": MODEL, "messages": messages,
                       "max_tokens": 400, "temperature": temperature}).encode()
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


def tool_block(arm):
    if arm == "split":
        return ("read(entity): return the current status of one entity.\n"
                "write(entity, value): set one entity's status to value.\n"
                "done(): finish.")
    return ("act(entity, mode, value): perform one operation on one entity.\n"
            "  mode=\"read\"  -> return the entity's current status; value is ignored.\n"
            "  mode=\"write\" -> set the entity's status to value.\n"
            "done(): finish.")


def rollout(arm, m, seed):
    rng = random.Random(seed)
    ents = [f"e{i}" for i in range(N_ENT)]
    state = {e: rng.choice(STATUSES) for e in ents}
    target = rng.sample(ents, m)

    expected = dict(state)
    for e in target:
        if expected[e] == "BUSY":
            expected[e] = "READY"

    init = "\n".join(f"  {e}: {v}" for e, v in state.items())
    sys_prompt = (
        f"You are an operations agent controlling {N_ENT} entities.\n"
        f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
        f"Tools:\n{tool_block(arm)}\n\n"
        f"You have already observed the full state at time 0:\n{init}\n\n"
        "Reply with exactly one JSON object per turn, either\n"
        '  {"tool": "<name>", "args": {...}}\n'
        'or\n'
        '  {"answer": "<string>"}\n'
        "No other text."
    )
    instruction = (
        "Task: for these entities, if an entity's status is BUSY set it to READY, "
        "otherwise leave it unchanged: " + ", ".join(target) + ".\n"
        "When finished, answer with the word DONE."
    )

    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction}]

    calls = 0
    writes = 0
    wrong_writes = 0
    answer = None

    for step in range(MAX_STEPS):
        raw = call(messages)
        mm = re.search(r"\{.*\}", raw, re.S)
        if not mm:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Invalid. Reply with one JSON object."})
            continue
        try:
            act = json.loads(mm.group(0))
        except Exception:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Invalid JSON. Try again."})
            continue
        messages.append({"role": "assistant", "content": json.dumps(act)})

        if "answer" in act:
            answer = str(act["answer"]).strip()
            break

        name = act.get("tool")
        args = act.get("args") or {}
        calls += 1

        if name == "done":
            res = "finished"
        elif arm == "split" and name == "read":
            ent = str(args.get("entity", ""))
            res = state.get(ent, f"ERROR no such entity {ent}")
        elif arm == "split" and name == "write":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                writes += 1
                if ent in target and val != "READY":
                    wrong_writes += 1
            res = f"ok {ent}={val}"
        elif arm == "mode" and name == "act":
            ent = str(args.get("entity", ""))
            mode = str(args.get("mode", "")).strip().strip('"').lower()
            val = str(args.get("value", ""))
            if ent not in state:
                res = f"ERROR no such entity {ent}"
            elif mode == "read":
                res = state[ent]
            elif mode == "write":
                state[ent] = val
                writes += 1
                if ent in target and val != "READY":
                    wrong_writes += 1
                res = f"ok {ent}={val}"
            else:
                res = f"ERROR unknown mode {mode}"
        else:
            res = f"Unknown tool {name}"

        messages.append({"role": "user", "content": f"TOOL RESULT = {res}"})

    state_ok = all(state[e] == expected[e] for e in ents)
    return {"arm": arm, "m": m, "seed": seed, "calls": calls, "writes": writes,
            "wrong_writes": wrong_writes, "state_ok": state_ok,
            "answer": answer}


def main():
    ms = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1
                           else "2,4,8".split(","))]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    jobs = [(arm, m, s) for arm in ("split", "mode") for m in ms for s in range(seeds)]
    print(f"{len(jobs)} episodes, model={MODEL}, m={ms}", flush=True)
    t0 = time.time()
    rows = []
    with open(OUT, "w") as f:
        def work(j):
            try:
                return rollout(*j)
            except Exception as e:
                return {"error": str(e), "job": j}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, r in enumerate(ex.map(work, jobs)):
                rows.append(r)
                f.write(json.dumps(r) + "\n"); f.flush()
                if "error" in r:
                    print(f"ERR {r['job']} {r['error']}", flush=True)
                else:
                    print(f"[{i+1}/{len(jobs)}] {r['arm']:5s} m={r['m']:2d} "
                          f"calls={r['calls']:2d} ok={int(r['state_ok'])} "
                          f"({time.time()-t0:.0f}s)", flush=True)

    print("\n=== summary ===")
    for arm in ("split", "mode"):
        for m in ms:
            rs = [r for r in rows if r.get("arm") == arm and r.get("m") == m]
            if not rs:
                continue
            n = len(rs)
            print(f"{arm:5s} m={m:2d}  success={sum(r['state_ok'] for r in rs)/n:.2f}  "
                  f"calls={sum(r['calls'] for r in rs)/n:.1f}  "
                  f"wrong_writes={sum(r['wrong_writes'] for r in rs)}")


if __name__ == "__main__":
    main()