#!/usr/bin/env python3
"""Action-space channel: does tool granularity behave at all?

Two tool sets are capability-complete, have the same number of tools, and have
description text of matched length. They differ only in action granularity:

  fine   write_one(e, v)   -> one call per entity
  batch  write_batch(ids, v) -> one call for any number of entities

Task: set m named entities to a value, then report the count of that value.
m sweeps 1..12. Success is checked against the resulting world state, not
against the model's own claim.

If the action-space channel is inert (as the in-context channel proved to be),
the two arms' success curves should move together. If granularity matters, they
cross: fine fails from too many calls / state tracking, batch fails from
argument construction as m grows.

Usage: granularity_pilot.py [m_list] [seeds]
"""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ["DEEPSEEK_API_KEY"]
MODEL = os.environ.get("FRAME_MODEL", "deepseek-chat")
OUT = "/home/liyang/agent_idea/pilot/granularity_results.jsonl"

STATUSES = ["READY", "BUSY", "ERROR", "OFFLINE"]
N_ENT = int(os.environ.get("GRAN_N", "12"))
MAX_STEPS = int(os.environ.get("GRAN_STEPS", "120"))

# padding keeps the two tool blocks within a few tokens of each other
PAD = ("Note: every tool returns a short confirmation string. Failures are "
       "reported inline and never raise exceptions.")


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
    if arm == "fine":
        return ("write_one(entity, value): set one entity's status to value.\n"
                "read_one(entity): return one entity's status.\n"
                "count(value): return how many entities have this status.\n" + PAD)
    return ("write_batch(entities, value): set every entity in the list to value.\n"
            "read_batch(entities): return the status of every entity in the list.\n"
            "count(value): return how many entities have this status.\n" + PAD)


def rollout(arm, m, seed):
    rng = random.Random(seed)
    ents = [f"e{i}" for i in range(N_ENT)]
    state = {e: rng.choice(STATUSES) for e in ents}
    target_ents = rng.sample(ents, m)
    value = "READY"

    expected = dict(state)
    for e in target_ents:
        expected[e] = value
    truth_count = sum(1 for v in expected.values() if v == value)

    init = "\n".join(f"  {e}: {v}" for e, v in state.items())
    tlist = ", ".join(target_ents)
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
    instruction = (f"Task: set these entities to {value}: {tlist}. Then answer: "
                   f"how many entities have status {value}? Answer with just the number.")

    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction}]

    calls = 0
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

        if name == "write_one":
            ent, val = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = val
                res = f"ok {ent}={val}"
            else:
                res = f"ERROR no such entity {ent}"
        elif name == "read_one":
            ent = str(args.get("entity", ""))
            res = state.get(ent, f"ERROR no such entity {ent}")
        elif name == "write_batch":
            ids = args.get("entities") or []
            if isinstance(ids, str):
                ids = [x.strip() for x in ids.split(",") if x.strip()]
            val = str(args.get("value", ""))
            done = []
            for ent in ids:
                if ent in state:
                    state[ent] = val
                    done.append(ent)
            res = f"ok set {len(done)} entities to {val}"
        elif name == "read_batch":
            ids = args.get("entities") or []
            if isinstance(ids, str):
                ids = [x.strip() for x in ids.split(",") if x.strip()]
            res = json.dumps({e: state[e] for e in ids if e in state})
        elif name == "count":
            val = str(args.get("value", ""))
            res = str(sum(1 for v in state.values() if v == val))
        else:
            res = f"Unknown tool {name}"

        messages.append({"role": "user", "content": f"TOOL RESULT {name} = {res}"})

    state_ok = all(state[e] == expected[e] for e in ents)
    ans_ok = answer is not None and answer.strip() == str(truth_count)
    return {"arm": arm, "m": m, "seed": seed, "calls": calls,
            "state_ok": state_ok, "ans_ok": ans_ok, "success": state_ok and ans_ok,
            "answer": answer, "truth": truth_count}


def main():
    ms = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1
                           else "1,2,4,8,12".split(","))]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    jobs = [(arm, m, s) for arm in ("fine", "batch") for m in ms for s in range(seeds)]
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
                          f"calls={r['calls']:2d} state={int(r['state_ok'])} "
                          f"ans={int(r['ans_ok'])} ({time.time()-t0:.0f}s)", flush=True)

    print("\n=== summary ===")
    for arm in ("fine", "batch"):
        for m in ms:
            rs = [r for r in rows if r.get("arm") == arm and r.get("m") == m]
            if not rs:
                continue
            n = len(rs)
            print(f"{arm:5s} m={m:2d}  success={sum(r['success'] for r in rs)/n:.2f}  "
                  f"state_ok={sum(r['state_ok'] for r in rs)/n:.2f}  "
                  f"ans_ok={sum(r['ans_ok'] for r in rs)/n:.2f}  "
                  f"calls={sum(r['calls'] for r in rs)/n:.1f}")


if __name__ == "__main__":
    main()