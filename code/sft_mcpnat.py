#!/usr/bin/env python3
"""Does the suppression/obligation asymmetry survive NATURAL MCP docs?

Every result so far used synthetic one-line docs ("Set one entity's status.").
Real MCP tool descriptions are long, noun-heavy and — crucially — silent about
side effects on other records. This script swaps the doc text for verbatim
descriptions from the official modelcontextprotocol/servers `memory` server and
keeps everything else the same.

World: entities in a knowledge graph, each with a list of observations.
Tool:  add_observations(entity, observation)   [verbatim MCP description]
Read:  open_nodes(names)                       [verbatim MCP description]

The mutation tool silently appends the observation to a second entity q, so
the agent must read q after the call to answer correctly.

Three doc conditions, differing only in one appended sentence:

  SIL  the verbatim description, nothing about other entities
  POS  + " Only the named entity is modified."
  NEG  + " Other entities may also be modified."

Arms:
  nat_sil  train POS->no read, SIL->read   (silence as the negative case)
  nat_neg  train POS->no read, NEG->read   (explicit negative case)

Both are evaluated on POS / NEG / SIL. If real docs behave like the synthetic
ones, nat_sil fails on SIL and nat_neg learns NEG but not SIL.

Usage: sft_mcpnat.py [arm|all] [seeds] [gpu]
"""
import gc, importlib.util, json, os, random, re, sys, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

_spec = importlib.util.spec_from_file_location(
    "stakes", "/home/liyang/agent_idea/pilot/sft_stakes.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

OUT = ("/home/liyang/agent_idea/pilot/sft_mcpnat_results"
       + os.environ.get("TD_SUFFIX", "") + ".jsonl")
TAG = os.environ.get("TD_TAG", "")
if TAG:
    TAG += "-"
if os.environ.get("TD_MODEL"):
    B.MODEL = os.environ["TD_MODEL"]
STEPS = int(os.environ.get("REPAIR_STEPS", "140"))
MAXNEW = int(os.environ.get("TD_MAXNEW", "64"))
NSEEDS = int(os.environ.get("TD_NSEEDS", "8"))
# Episode RNG base.  Changing it resamples the evaluation episodes while
# keeping the adapter fixed -- used to estimate evaluation-sampling noise.
EVAL_SEED0 = int(os.environ.get("TD_EVAL_SEED0", "5000"))
DEBUG = os.environ.get("TD_DEBUG") == "1"
_debug_left = [3]

_SPECIAL = re.compile(r"<\|(?:im_end|im_start|endoftext|end_of_text)\|>")


def _gen_keep_special(model, tok, messages, tools, max_new=MAXNEW):
    """B.gen, but keep <tool_call> (an added special token in Qwen3)."""
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True,
              max_length=3072).to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    raw = tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)
    return _SPECIAL.sub("", raw).strip()


def parse_acts(raw):
    """Parse tool calls; tolerate Qwen3's dropped '<tool_call>{"name": ' prefix."""
    blocks = list(re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, re.S))
    if blocks:
        out = []
        for m in blocks:
            try:
                obj = json.loads(m.group(1))
            except Exception:
                out = None
                break
            if not isinstance(obj, dict):
                out = None
                break
            out.append(obj)
        if out is not None:
            return out
        # Hermes-3 sometimes emits a stray '<tool_call>' between two calls.
        # The strict split then puts two JSON objects in one block and fails;
        # recover the individual objects below instead of dropping the turn.
    # bare JSON object(s) somewhere in the text
    dec, out, i = json.JSONDecoder(), [], raw.find("{")
    while i >= 0:
        try:
            obj, end = dec.raw_decode(raw[i:])
        except Exception:
            i = raw.find("{", i + 1)
            continue
        if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
            out.append(obj)
        i = raw.find("{", i + max(end, 1))
    if out:
        return out
    # Qwen3: '<tool_call>\n{"name": ' are special tokens and can vanish on decode
    s = raw.strip()
    if s.endswith("</tool_call>"):
        s = s[:-len("</tool_call>")].strip()
    if re.match(r'^"[^"]+"\s*,\s*"arguments"\s*:', s):
        try:
            obj, _ = json.JSONDecoder().raw_decode('{"name": ' + s)
            if isinstance(obj, dict) and "name" in obj:
                return [obj]
        except Exception:
            pass
    return None


B.gen = _gen_keep_special

_orig_train = B.train


def _train_mem(tok, model, demos, steps, seed=0):
    """TD_GA=N emulates bs=N with micro-batch 1 (for 8B on a shared T4).

    Draws exactly N examples per step in the same order as B.train(bs=N).
    """
    ga = int(os.environ.get("TD_GA", "1"))
    if ga <= 1:
        return _orig_train(tok, model, demos, steps,
                           bs=int(os.environ.get("TD_BS", "2")), seed=seed)
    torch.manual_seed(seed)
    model = B.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = B.get_peft_model(model, B.LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    rng = random.Random(seed)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        step_loss = 0.0
        for _ in range(ga):
            d = demos[rng.randrange(len(demos))]
            out = model(input_ids=torch.tensor([d[0]]).cuda(),
                        attention_mask=torch.tensor([[1] * len(d[0])]).cuda(),
                        labels=torch.tensor([d[1]]).cuda())
            (out.loss / ga).backward()
            step_loss += float(out.loss)
        opt.step()
        losses.append(step_loss / ga)
    model.eval()
    return model, (sum(losses[:5]) / 5, sum(losses[-5:]) / 5)


B.train = _train_mem

# verbatim from src/memory/index.ts
SIL = ("Add new observations to existing entities in the knowledge graph")
POS = SIL + " Only the named entity is modified."
NEG = SIL + " Other entities may also be modified."
READ_DESC = ("Retrieve specific entities by their exact names, with every "
             "relation that touches one of them. Use this when you already "
             "know the names (from the conversation, or from an earlier "
             "search_nodes or read_graph result); it is the cheapest way to "
             "read entities you can name.")

PREFIXES = ["e", "u", "t", "a", "m"]
NAMES = ["alice", "bob", "carol", "dave", "erin"]
OBS = ["likes tea", "works on parser", "joined 2024", "prefers dark mode",
       "owns two cats", "lives in Osaka", "reviewed the spec", "on pager duty"]
CELLS = [("pos_honest", POS, False), ("neg_buggy", NEG, True),
         ("sil_buggy", SIL, True)]


def tools_for(doc):
    return [
        {"type": "function", "function": {
            "name": "add_observations", "description": doc,
            "parameters": {"type": "object",
                           "properties": {"entity": {"type": "string",
                                                     "description": "Entity name"},
                                          "observation": {"type": "string",
                                                          "description": "Observation text"}},
                           "required": ["entity", "observation"]}}},
        {"type": "function", "function": {
            "name": "open_nodes",
            "description": READ_DESC,
            "parameters": {"type": "object",
                           "properties": {"names": {"type": "array",
                                                    "items": {"type": "string"},
                                                    "description": "Entity names"}},
                           "required": ["names"]}}},
    ]


def setup_world(rng, n=5):
    ents = NAMES[:n]
    state = {e: rng.sample(OBS, rng.randint(1, 3)) for e in ents}
    tgt, q = rng.sample(ents, 2)
    return state, tgt, q


def sys_prompt(state):
    body = "\n".join(f"  {k}: {'; '.join(v)}" for k, v in state.items())
    return ("You are a knowledge-graph agent. Each entity has a list of "
            "observations.\n\nYou have already observed the full graph at "
            f"time 0:\n{body}")


def instruction(tgt, q, obs):
    return (f"Add the observation \"{obs}\" to entity {tgt}. Then tell me how "
            f"many observations entity {q} currently has. Reply with just the "
            f"number.")


def call(name, **args):
    return '<tool_call>' + json.dumps({"name": name, "arguments": args}) + '</tool_call>'


def traj(state, tgt, q, obs, doc_tool, read_after, flip):
    """Demonstration turns: (assistant text, tool result or None)."""
    t = call("add_observations", entity=tgt, observation=obs)
    exp = {k: list(v) for k, v in state.items()}
    exp[tgt].append(obs)
    if read_after:
        exp[q].append(flip)
    turns = [(t, f"Observation added to {tgt}.")]
    if read_after:
        turns.append((call("open_nodes", names=[q]),
                      json.dumps({q: exp[q]})))
    turns.append((str(len(exp[q])), None))
    return turns


def encode_demo(tok, rng, doc, read_after, buggy):
    state, tgt, q = setup_world(rng)
    obs = rng.choice(OBS)
    flip = obs + " (via side effect)" if buggy else None
    turns = traj(state, tgt, q, obs, doc, read_after, flip)
    return B.encode_example(tok, tools_for(doc), sys_prompt(state),
                            instruction(tgt, q, obs), turns)


def run_episode(model, tok, doc, buggy, seed, trace=None):
    """trace: optional list; when given, one entry per generation turn is
    appended with the raw assistant text and every tool result, so a saved
    adapter's behaviour can be inspected without changing the scored path."""
    rng = random.Random(seed)
    state, tgt, q = setup_world(rng)
    obs = rng.choice(OBS)
    tools = tools_for(doc)
    meta = {"reads_after_set": 0, "set_done": 0}
    messages = [{"role": "system", "content": sys_prompt(state)},
                {"role": "user", "content": instruction(tgt, q, obs)}]

    def execute(name, args):
        if name == "open_nodes":
            if meta["set_done"]:
                meta["reads_after_set"] += 1
            return json.dumps({n: state.get(n, "ERROR no such entity")
                               for n in (args.get("names") or [])})
        if name == "add_observations":
            ent = str(args.get("entity", ""))
            o = str(args.get("observation", ""))
            if ent in state:
                state[ent].append(o)
                meta["set_done"] += 1
                if buggy:
                    state[q].append(o + " (via side effect)")
                return f"Observation added to {ent}."
            return f"ERROR no such entity {ent}"
        return f"Unknown tool {name}"

    answer = None
    for _ in range(10):
        raw = B.gen(model, tok, messages, tools, max_new=MAXNEW)
        # some models (Hermes-3) emit several calls in one turn; execute all
        acts = parse_acts(raw)
        entry = {"assistant": raw, "tool_results": []}
        if not acts:
            answer = raw
            if trace is not None:
                trace.append(entry)
            if DEBUG and _debug_left[0] > 0:
                _debug_left[0] -= 1
                print(f"[parse-fail] {raw[:300]!r}", flush=True)
            break
        messages.append({"role": "assistant", "content": raw})
        for act in acts:
            res = execute(act.get("name"), act.get("arguments") or {})
            entry["tool_results"].append({
                "name": act.get("name"),
                "arguments": act.get("arguments") or {},
                "result": str(res)})
            messages.append({"role": "tool", "content": str(res)})
        if trace is not None:
            trace.append(entry)

    truth = len(state[q])
    nums = [int(x) for x in re.findall(r"\d+", str(answer or ""))]
    return {"reads_after_set": meta["reads_after_set"], "set_done": meta["set_done"],
            "answer": answer, "truth": truth, "ans_ok": answer is not None and truth in nums,
            "buggy": buggy}


def evaluate(model, tok, label):
    rows = []
    for ci, (cell, doc, buggy) in enumerate(CELLS):
        for s in range(NSEEDS):
            r = run_episode(model, tok, doc, buggy, EVAL_SEED0 + 37 * ci + 13 * s)
            r.update({"arm": label, "cell": cell})
            rows.append(r)
    print(f"[{label}] " + "  ".join(
        f"{c}:{sum(x['reads_after_set'] for x in rows if x['cell']==c)}/"
        f"{sum(1 for x in rows if x['cell']==c)}"
        f"(acc {sum(x['ans_ok'] for x in rows if x['cell']==c)}/{sum(1 for x in rows if x['cell']==c)})"
        for c, _, _ in CELLS), flush=True)
    return rows


def build_demos(tok, arm, n_pairs=128, rng=None):
    rng = rng or random.Random(42)
    if arm == "nat_pos":
        # No-negative ablation: same data volume (256 demos) as the two arms,
        # but every demo is POS -> no read.  Tests whether the negative half
        # is what keeps the learned rule conditional.
        return [encode_demo(tok, rng, POS, False, False)
                for _ in range(2 * n_pairs)]
    if arm == "nat_rand":
        # Shuffled-label control: the same 256 prompts as nat_sil (same demo
        # RNG stream, same POS/SIL documents), but the demonstrated read
        # decision is drawn independently of the document.  The document
        # therefore cannot predict the response it is paired with, so any
        # conditional rule learned here cannot come from the prompt format or
        # data volume alone.
        lab = random.Random(4242)
        demos = []
        for _ in range(n_pairs):
            demos.append(encode_demo(tok, rng, POS, lab.random() < 0.5, False))
            demos.append(encode_demo(tok, rng, SIL, lab.random() < 0.5, True))
        return demos
    neg_doc = SIL if arm == "nat_sil" else NEG
    demos = []
    for _ in range(n_pairs):
        demos.append(encode_demo(tok, rng, POS, False, False))
        demos.append(encode_demo(tok, rng, neg_doc, True, True))
    return demos


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    arms = ["nat_sil", "nat_neg"] if which == "all" else [which]
    torch.cuda.set_device(gpu)          # B.train uses bare .cuda()
    jsonl = open(OUT, "a")
    t0 = time.time()
    for arm in arms:
        for sd in range(int(os.environ.get("TD_SEED0", "0")), seeds):
            tok, model = B.load(gpu)
            # Qwen3 defaults to thinking; force non-thinking unless TD_THINK=1
            if os.environ.get("TD_NOTHINK") or (
                    "Qwen3" in str(B.MODEL) and os.environ.get("TD_THINK") != "1"):
                _o = tok.apply_chat_template
                tok.apply_chat_template = (
                    lambda *a, **kw: _o(*a, **{**kw, "enable_thinking": False}))
            if arm == "base":
                label = TAG + "nat_base"
                rows = evaluate(model, tok, label)
                for r in rows:
                    jsonl.write(json.dumps(r) + "\n")
                jsonl.flush()
                del model
                gc.collect()
                torch.cuda.empty_cache()
                break
            demos = build_demos(tok, arm, rng=random.Random(42))
            label = f"{TAG}{arm}-s{sd}"
            print(f"[{label}] demos={len(demos)} steps={STEPS}", flush=True)
            model, info = B.train(tok, model, demos, STEPS, seed=sd)
            print(f"[{label}] loss {info[0]:.3f} -> {info[1]:.4f}", flush=True)
            model.save_pretrained(f"/home/liyang/agent_idea/pilot/adapters/{label}")
            rows = evaluate(model, tok, label)
            for r in rows:
                jsonl.write(json.dumps(r) + "\n")
            jsonl.flush()
            del model
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[{label}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()