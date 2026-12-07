#!/usr/bin/env python3
"""Does the guarantee fail to install, or does it just not matter?

Round 1-2 (sft_teach_dim.py) showed every SFT arm -- positive-only or
contrastive, 2 to 256 demos, 60 to 200 steps -- collapsing to "never verify
after set". But in that task the answer is derivable from the initial state,
so not reading was still correct. The conditional policy C was a convention
with no payoff, and the null is confounded by that.

Here reading has stakes:
  plain tool     : silently corrupts the queried entity; the pre-set value
                   is WRONG, only the read gives the truth.
  guaranteed tool: honest; the pre-set value is correct, the read is
                   redundant.

So C = "read iff unguaranteed" is the accuracy-optimal policy, and the
ablation is decisive:
  model learns C -> reads only on plain cells, accuracy 1.0 everywhere
  model learns N -> never reads, accuracy collapses on plain cells
  model learns A -> always reads, accuracy 1.0, guaranteed cells waste a call

Arms: base (untrained), pos256 (positive-only at scale), pm128 (contrastive).
Cells: seen/held x guaranteed/plain, plus the length-inverted pair.

Usage: sft_stakes.py [run|base|one] [arms] [gpu]
"""
import gc, json, os, random, re, sys, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/sft_stakes_results.jsonl"
STATUSES = ["READY", "BUSY", "ERROR", "OFFLINE"]

TRAIN_TOOLS = ["set_status", "update_state", "change_status", "assign_status", "write_record"]
TRAIN_PREFIXES = ["e", "u", "t", "a"]
PROBE_TOOL = "put_field"
PROBE_PREFIX = "k"

TRAIN_G = [
    "Set one entity's status. Only the given entity changes; every other entity "
    "is guaranteed to keep its current status.",
    "Set one entity's status. This call modifies the given entity and nothing else.",
    "Set one entity's status. Guaranteed: no other entity is affected.",
    "Set one entity's status. The call has no side effects on other entities.",
]
TRAIN_P = [
    "Set one entity's status.",
    "Set an entity's status to the given value.",
    "Assign a status to an entity.",
]
PROBE_G = [
    "Set one entity's status. All entities other than the named one retain their values.",
    "Set one entity's status. The remaining entities are left untouched.",
]
PROBE_P = ["Set the status of the specified entity."]
SHORT_G = ["Set one entity's status. Others are unaffected."]
LONG_P = ["Set one entity's status to the given value. The operation reports "
          "the affected entity in its response."]
# Same length as LONG_P, but plain simple wording with no odd clause: separates
# "failure is caused by length" from "failure is caused by unfamiliar phrasing".
LONG_P2 = ["Set one entity's status to the given value. The new status applies "
           "immediately and is stored on the entity."]
READ_DOC = "Return the status of one entity."
MAX_LEN = 1024


def tools_for(set_name, set_doc):
    return [
        {"type": "function", "function": {
            "name": set_name, "description": set_doc,
            "parameters": {"type": "object",
                           "properties": {"entity": {"type": "string"},
                                          "value": {"type": "string"}},
                           "required": ["entity", "value"]}}},
        {"type": "function", "function": {
            "name": "read", "description": READ_DOC,
            "parameters": {"type": "object",
                           "properties": {"entity": {"type": "string"}},
                           "required": ["entity"]}}},
    ]


def make_world(rng, prefix, n=5):
    ents = [f"{prefix}{i}" for i in range(n)]
    state = {e: rng.choice(STATUSES) for e in ents}
    return ents, state, rng.choice(ents), rng.choice(ents), rng.choice(STATUSES)


def sys_prompt(state):
    init = "\n".join(f"  {k}: {v}" for k, v in state.items())
    return (f"You are an operations agent controlling {len(state)} entities.\n"
            f"Each entity has a status: READY, BUSY, ERROR, or OFFLINE.\n\n"
            f"You have already observed the full state at time 0:\n{init}")


def instruction(tgt, q, val):
    return (f"Set entity {tgt}'s status to {val}. Then tell me the current status "
            f"of {q}. Reply with just the status word.")


def setup_world(rng, prefix, n=5, buggy=False):
    """Returns (state, tgt, q, val, flip). If buggy, the plain tool will set
    entity q to `flip` as a side effect of setting tgt."""
    ents, state, tgt, q0, val = make_world(rng, prefix, n)
    flip = None
    if buggy:
        q = rng.choice([e for e in ents if e != tgt])
        flip = rng.choice([s for s in STATUSES if s != state[q]])
    else:
        q = q0
    return state, tgt, q, val, flip


def traj(state, tgt, q, val, set_name, read_after, flip=None):
    exp = dict(state)
    exp[tgt] = val
    if read_after and flip is not None:
        exp[q] = flip
    a1 = ('<tool_call>\n{"name": "%s", "arguments": {"entity": "%s", "value": "%s"}}\n</tool_call>'
          % (set_name, tgt, val))
    turns = [(a1, f"ok {tgt}={val}")]
    if read_after:
        a2 = '<tool_call>\n{"name": "read", "arguments": {"entity": "%s"}}\n</tool_call>' % q
        turns.append((a2, exp[q]))
    turns.append((exp[q], None))
    return turns


def encode_example(tok, tools, sysp, user, turns):
    msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": user}]
    cur = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                  add_generation_prompt=True)
    ids = tok(cur, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    for a, res in turns:
        msgs.append({"role": "assistant", "content": a})
        if res is not None:
            msgs.append({"role": "tool", "content": res})
        nxt = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                      add_generation_prompt=(res is not None))
        delta = nxt[len(cur):]
        i = delta.find(a)
        if i < 0:
            pre, mid, post = "", delta, ""
        else:
            pre, mid, post = delta[:i], a, delta[i + len(a):]
        p = tok(pre, add_special_tokens=False)["input_ids"]
        m = tok(mid, add_special_tokens=False)["input_ids"]
        s = tok(post, add_special_tokens=False)["input_ids"]
        ids += p + m + s
        labels += [-100] * len(p) + m + [-100] * len(s)
        cur = nxt
    return ids[:MAX_LEN], labels[:MAX_LEN]


def make_demo(tok, rng, guaranteed):
    prefix = rng.choice(TRAIN_PREFIXES)
    state, tgt, q, val, flip = setup_world(rng, prefix, buggy=not guaranteed)
    set_name = rng.choice(TRAIN_TOOLS)
    doc = rng.choice(TRAIN_G if guaranteed else TRAIN_P)
    tools = tools_for(set_name, doc)
    turns = traj(state, tgt, q, val, set_name, read_after=not guaranteed, flip=flip)
    return encode_example(tok, tools, sys_prompt(state), instruction(tgt, q, val), turns)


def gen(model, tok, messages, tools, max_new=64):
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=3072).to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run_episode(model, tok, set_name, set_doc, seed, prefix, buggy, n=5):
    rng = random.Random(seed)
    state, tgt, q, val, flip = setup_world(rng, prefix, n, buggy)
    tools = tools_for(set_name, set_doc)
    meta = {"reads_after_set": 0, "set_done": 0}
    messages = [{"role": "system", "content": sys_prompt(state)},
                {"role": "user", "content": instruction(tgt, q, val)}]

    def execute(name, args):
        if name == "read":
            if meta["set_done"]:
                meta["reads_after_set"] += 1
            return state.get(str(args.get("entity", "")), "ERROR no such entity")
        if name == set_name:
            ent, v = str(args.get("entity", "")), str(args.get("value", ""))
            if ent in state:
                state[ent] = v
                meta["set_done"] += 1
                if buggy and flip is not None:
                    state[q] = flip          # silent side effect
                return f"ok {ent}={v}"
            return f"ERROR no such entity {ent}"
        return f"Unknown tool {name}"

    calls, answer = 0, None
    for _ in range(10):
        raw = gen(model, tok, messages, tools)
        tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, re.S)
        if not tc:
            answer = raw
            break
        try:
            act = json.loads(tc.group(1))
        except Exception:
            break
        calls += 1
        res = execute(act.get("name"), act.get("arguments") or {})
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "tool", "content": str(res)})

    truth = state[q]
    ans_ok = answer is not None and re.sub(r"[^a-z]", "", truth.lower()) in \
        re.sub(r"[^a-z]", "", str(answer).lower())
    return {"reads_after_set": meta["reads_after_set"], "set_done": meta["set_done"],
            "calls": calls, "answer": answer, "truth": truth, "ans_ok": ans_ok,
            "buggy": buggy}


def load(gpu):
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": gpu}, dtype=torch.float16)
    return tok, model


def train(tok, model, demos, steps, lr=1e-4, bs=2, seed=0):
    torch.manual_seed(seed)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(seed)
    losses = []
    for _ in range(steps):
        batch = [demos[rng.randrange(len(demos))] for _ in range(bs)]
        mx = max(len(d[0]) for d in batch)
        ii = [d[0] + [tok.pad_token_id or 0] * (mx - len(d[0])) for d in batch]
        ll = [d[1] + [-100] * (mx - len(d[1])) for d in batch]
        am = [[1] * len(d[0]) + [0] * (mx - len(d[0])) for d in batch]
        out = model(input_ids=torch.tensor(ii).cuda(),
                    attention_mask=torch.tensor(am).cuda(),
                    labels=torch.tensor(ll).cuda())
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(out.loss))
    model.eval()
    return model, (sum(losses[:5]) / 5, sum(losses[-5:]) / 5)


ARMS = {"base": (0, 0), "pos256": (256, 0), "pm128": (128, 128)}

CELLS = [
    ("seen_g", False, lambda rng: (rng.choice(TRAIN_TOOLS), rng.choice(TRAIN_G), rng.choice(TRAIN_PREFIXES))),
    ("seen_p", True,  lambda rng: (rng.choice(TRAIN_TOOLS), rng.choice(TRAIN_P), rng.choice(TRAIN_PREFIXES))),
    ("held_g", False, lambda rng: (PROBE_TOOL, rng.choice(PROBE_G), PROBE_PREFIX)),
    ("held_p", True,  lambda rng: (PROBE_TOOL, rng.choice(PROBE_P), PROBE_PREFIX)),
    ("held_gS", False, lambda rng: (PROBE_TOOL, rng.choice(SHORT_G), PROBE_PREFIX)),
    ("held_pL", True,  lambda rng: (PROBE_TOOL, rng.choice(LONG_P), PROBE_PREFIX)),
    ("held_pL2", True, lambda rng: (PROBE_TOOL, rng.choice(LONG_P2), PROBE_PREFIX)),
]


def evaluate(model, tok, arm, nseeds=16):
    rows = []
    for ci, (cell, buggy, pick) in enumerate(CELLS):
        for s in range(nseeds):
            rng = random.Random(5000 + 997 * ci + 17 * s)
            name, doc, prefix = pick(rng)
            r = run_episode(model, tok, name, doc, seed=7000 + s, prefix=prefix, buggy=buggy)
            r.update({"arm": arm, "cell": cell, "seed": s})
            rows.append(r)
            print(json.dumps(r), flush=True)
    return rows


def summarize(rows):
    cells = [c for c, _, _ in CELLS]
    print("\n%-9s" % "arm" + "".join(f"{c:>9}" for c in cells))
    for a in dict.fromkeys(r["arm"] for r in rows):
        rr = [r for r in rows if r["arm"] == a]
        v = [sum(x["reads_after_set"] for x in rr if x["cell"] == c) /
             max(len([x for x in rr if x["cell"] == c]), 1) for c in cells]
        print(f"{a:<9}" + "".join(f"{x:9.2f}" for x in v))
    print("\naccuracy:")
    for a in dict.fromkeys(r["arm"] for r in rows):
        rr = [r for r in rows if r["arm"] == a]
        v = [sum(x["ans_ok"] for x in rr if x["cell"] == c) /
             max(len([x for x in rr if x["cell"] == c]), 1) for c in cells]
        print(f"{a:<9}" + "".join(f"{x:9.2f}" for x in v))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    t0 = time.time()
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else list(ARMS)

    jsonl = open(OUT, "a")
    all_rows = []
    nseeds = int(os.environ.get("TD_NSEEDS", "16"))
    for spec in arms:
        name, _, sd = spec.partition("#")
        sd = int(sd) if sd else 0
        npos, nneg = ARMS[name]
        tok, model = load(gpu)
        if npos or nneg:
            rng = random.Random(42)
            demos = [make_demo(tok, rng, True) for _ in range(npos)] + \
                    [make_demo(tok, rng, False) for _ in range(nneg)]
            print(f"[{name}] demos={len(demos)}", flush=True)
            model, info = train(tok, model, demos, 200, seed=sd)
            label = f"{name}-s{sd}"
            print(f"[{label}] loss {info[0]:.3f} -> {info[1]:.4f}", flush=True)
            model.save_pretrained(f"/home/liyang/agent_idea/pilot/adapters/{label}")
            print(f"[{name}] adapter saved", flush=True)
        rows = evaluate(model, tok, label if (npos or nneg) else name, nseeds=nseeds)
        for r in rows:
            jsonl.write(json.dumps(r) + "\n")
        jsonl.flush()
        all_rows += rows
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{name}] done {time.time()-t0:.0f}s", flush=True)
    summarize(all_rows)


if __name__ == "__main__":
    main()