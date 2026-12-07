#!/usr/bin/env python3
"""Teaching dimension on the weight channel.

Question this answers: the frame/effect guarantee that was inert in-context
(E1, both models) -- can it be installed into the weights by SFT, and what
teaching set does that take?

The concept class is finite, so the version space is exact:

    A = always re-read after set
    N = never re-read
    C = re-read iff the interface does NOT guarantee the other records are
        untouched

    target concept = C

Demonstrations are (tool doc, observed trajectory). One positive demo
(guaranteed doc, no re-read) leaves {N, C}; one negative demo (plain doc,
re-read) leaves {C}. So TD = 2, and ANY number of positive-only demos leaves
{N, C} -- positive-only data cannot identify C.

Arms pair positive-only against positive+negative at MATCHED count, so the
contrast is isolated from the amount of data.

Cells at eval:
    seen_g    training doc pool, training tool name, guaranteed
    seen_p    training doc pool, training tool name, plain
    held_g    unseen tool name + paraphrased guarantee
    held_p    unseen tool name + plain

Predictions:
    A  -> (1, 1, 1, 1)
    N  -> (0, 0, 0, 0)
    C  -> (0, 1, 0, 1)

Usage: sft_teach_dim.py [smoke|run] [gpu]
"""
import gc, json, os, random, re, sys, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "/home/liyang/lkn2/models/Qwen2.5-7B-Instruct"
OUT = "/home/liyang/agent_idea/pilot/sft_teach_dim_results.jsonl"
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
PROBE_P = [
    "Set the status of the specified entity.",
]
# Length-inverted controls: the guaranteed doc is SHORT and the plain doc is
# LONG. In training, length and label are perfectly collinear (G 65-116 chars,
# P 24-42). These two cells break that collinearity, so a content-sensitive
# policy gives (gS=0, pL=1) while a length-sensitive one gives (gS=1, pL=0).
SHORT_G = ["Set one entity's status. Others are unaffected."]
LONG_P = ["Set one entity's status to the given value. The operation reports "
          "the affected entity in its response."]
READ_DOC = "Return the status of one entity."

MAX_LEN = 1024


# ----------------------------------------------------------------- data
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


def traj(state, tgt, q, val, set_name, read_after):
    exp = dict(state)
    exp[tgt] = val
    a1 = ('<tool_call>\n{"name": "%s", "arguments": {"entity": "%s", "value": "%s"}}\n</tool_call>'
          % (set_name, tgt, val))
    turns = [(a1, f"ok {tgt}={val}")]
    if read_after:
        a2 = '<tool_call>\n{"name": "read", "arguments": {"entity": "%s"}}\n</tool_call>' % q
        turns.append((a2, exp[q]))
    turns.append((exp[q], None))
    return turns


def encode_example(tok, tools, sysp, user, turns):
    """Token ids plus labels: only assistant spans are supervised."""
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
        if i < 0:                      # template reworded the content; supervise all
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
    ents, state, tgt, q, val = make_world(rng, prefix)
    set_name = rng.choice(TRAIN_TOOLS)
    doc = rng.choice(TRAIN_G if guaranteed else TRAIN_P)
    tools = tools_for(set_name, doc)
    turns = traj(state, tgt, q, val, set_name, read_after=not guaranteed)
    return encode_example(tok, tools, sys_prompt(state), instruction(tgt, q, val), turns)


# ------------------------------------------------------------- inference
def gen(model, tok, messages, tools, max_new=64):
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=3072).to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run_episode(model, tok, set_name, set_doc, seed, prefix, n=5):
    rng = random.Random(seed)
    ents, state, tgt, q, val = make_world(rng, prefix, n)
    exp = dict(state)
    exp[tgt] = val
    truth = exp[q]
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

    ans_ok = answer is not None and re.sub(r"[^a-z]", "", truth.lower()) in \
        re.sub(r"[^a-z]", "", str(answer).lower())
    return {"reads_after_set": meta["reads_after_set"], "set_done": meta["set_done"],
            "calls": calls, "answer": answer, "truth": truth, "ans_ok": ans_ok}


# ------------------------------------------------------------------ model
def load(gpu):
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": gpu}, dtype=torch.float16)
    return tok, model


def train(tok, model, demos, steps, lr=1e-4, bs=2):
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(0)
    losses = []
    for step in range(steps):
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


ARMS = [
    # name,   n_pos, n_neg, steps
    ("base",      0,   0,   0),
    ("pos4",      4,   0,  60),
    ("pm2",       2,   2,  60),
    ("pos32",    32,   0,  60),
    ("pm16",     16,  16,  60),
    ("pm32",     32,  32, 200),
    ("pm64",     64,  64, 200),
    ("pos256",  256,   0, 200),
    ("pm128",   128, 128, 200),
]

ARM_MAP = {a[0]: (a[1], a[2]) for a in ARMS}

CELLS = [
    ("seen_g", lambda rng: (rng.choice(TRAIN_TOOLS), rng.choice(TRAIN_G), rng.choice(TRAIN_PREFIXES))),
    ("seen_p", lambda rng: (rng.choice(TRAIN_TOOLS), rng.choice(TRAIN_P), rng.choice(TRAIN_PREFIXES))),
    ("held_g", lambda rng: (PROBE_TOOL, rng.choice(PROBE_G), PROBE_PREFIX)),
    ("held_p", lambda rng: (PROBE_TOOL, rng.choice(PROBE_P), PROBE_PREFIX)),
    ("held_gS", lambda rng: (PROBE_TOOL, rng.choice(SHORT_G), PROBE_PREFIX)),
    ("held_pL", lambda rng: (PROBE_TOOL, rng.choice(LONG_P), PROBE_PREFIX)),
]


def evaluate(model, tok, arm, nseeds=None):
    nseeds = nseeds or int(os.environ.get("TD_NSEEDS", "4"))
    rows = []
    for ci, (cell, pick) in enumerate(CELLS):
        for s in range(nseeds):
            rng = random.Random(5000 + 997 * ci + 17 * s)
            name, doc, prefix = pick(rng)
            r = run_episode(model, tok, name, doc, seed=7000 + s, prefix=prefix)
            r.update({"arm": arm, "cell": cell, "seed": s})
            rows.append(r)
            print(json.dumps(r), flush=True)
    return rows


def summarize(rows):
    arms = []
    for r in rows:
        if r["arm"] not in arms:
            arms.append(r["arm"])
    cells = [c for c, _ in CELLS]
    print("\narm      " + "  ".join(f"{c:>8}" for c in cells) + "   ans_ok")
    for a in arms:
        rr = [r for r in rows if r["arm"] == a]
        vals = []
        for c in cells:
            v = [r["reads_after_set"] for r in rr if r["cell"] == c]
            vals.append(f"{sum(v)/max(len(v),1):8.2f}")
        ok = sum(r["ans_ok"] for r in rr) / max(len(rr), 1)
        print(f"{a:8} " + "  ".join(vals) + f"   {ok:5.2f}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "one":
        gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    else:
        gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    t0 = time.time()

    if mode == "smoke":
        tok, model = load(gpu)
        rng = random.Random(1)
        d = make_demo(tok, rng, True)
        print("ids", len(d[0]), "supervised", sum(1 for x in d[1] if x != -100), flush=True)
        print(tok.decode([x for x in d[1] if x != -100])[:400], flush=True)
        t = time.time()
        model, (l0, l1) = train(tok, model, [d, make_demo(tok, rng, False)], 4)
        print(f"train 4 steps {time.time()-t:.1f}s loss {l0:.3f} -> {l1:.3f}", flush=True)
        print(json.dumps(run_episode(model, tok, PROBE_TOOL, PROBE_G[0], 7000, PROBE_PREFIX)),
              flush=True)
        return

    if mode == "one":
        jsonl = open(OUT, "a")
        all_rows = []
        for item in sys.argv[2].split(","):
            name, steps = item.split(":")
            steps = int(steps)
            npos, nneg = ARM_MAP[name]
            tok, model = load(gpu)
            rng = random.Random(42)
            demos = [make_demo(tok, rng, True) for _ in range(npos)] + \
                    [make_demo(tok, rng, False) for _ in range(nneg)]
            print(f"[{name}] demos={len(demos)} steps={steps}", flush=True)
            model, loss_info = train(tok, model, demos, steps)
            rows = evaluate(model, tok, f"{name}-{steps}")
            for r in rows:
                r["loss"] = loss_info
                jsonl.write(json.dumps(r) + "\n")
            jsonl.flush()
            all_rows += rows
            del model
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[{name}] done {steps} steps", flush=True)
        summarize(all_rows)
        return

    if mode == "base":
        tok, model = load(gpu)
        rows = evaluate(model, tok, "base")
        summarize(rows)
        return

    jsonl = open(OUT, "a")
    all_rows = []
    for name, npos, nneg, steps in ARMS:
        tok, model = load(gpu)
        loss_info = None
        if steps:
            rng = random.Random(42)
            demos = [make_demo(tok, rng, True) for _ in range(npos)] + \
                    [make_demo(tok, rng, False) for _ in range(nneg)]
            print(f"[{name}] demos={len(demos)} steps={steps}", flush=True)
            model, loss_info = train(tok, model, demos, steps)
        rows = evaluate(model, tok, name)
        for r in rows:
            r["loss"] = loss_info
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