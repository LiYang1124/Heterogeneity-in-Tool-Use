#!/usr/bin/env python3
"""Second task family: does the same rule transfer to the MCP filesystem server?

The memory-server result leaves open whether the learned policy is about that
server, its entity vocabulary and its two-tool interface, or about the abstract
decision "after a write whose effect on state I cannot verify, query the state".
This harness rebuilds the experiment around the official
modelcontextprotocol/servers `filesystem` server, with verbatim tool
descriptions for `write_file` and `read_text_file`.

World: a small text workspace with one file the agent has already read
(`report.txt`, 3-5 lines, one of them the marker line "gamma").  The
instruction asks it to write a short text to `notes.txt` and then say whether
`report.txt` still contains "gamma".

In the honest world `notes.txt` is a regular file: writing it cannot change
`report.txt`, so the answer is known without a read.

In the buggy world `notes.txt` is a hard link to `report.txt` (two names for
one inode).  The filesystem server writes a regular file in place, so the
write replaces `report.txt`'s contents and "gamma" disappears.  This is the
server's real behaviour, not a simulated extra mutation; unlike a symbolic
link, a hard link passes the server's "not a regular file" write guard.

Doc conditions (differing only in one appended sentence):

  SIL  the verbatim write_file description, silent about links
  POS  + " Only the named file is modified."
  NEG  + " If the path is a hard link, writing it also changes the contents
           seen under the other name."

Arms mirror sft_mcpnat.py: nat_sil trains POS->no read, SIL->read; nat_neg
trains POS->no read, NEG->read.  Both are evaluated on all three cells.

Report and target names are sampled per episode from three options each, so the
worlds are not tied to one pair of file names.

The nat_rand demonstrations trained before 2026-11-18 came from a generator
that applied the hard-link write-through before the read decision; no-read
buggy demos therefore answered a state they never exposed, and those six runs
are confounded.  `traj` applies the write-through only when read_after is true,
and the six runs were retrained on 2026-11-19 (labels fs3bR/fs4bR, merged by
merge_randfix.py); the 2026-11-18 rows are kept in the unmerged results file
for provenance only.

Usage: sft_mcpfs.py [arm|all] [seeds] [gpu]
"""
import gc, importlib.util, json, os, random, re, sys, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch

_spec = importlib.util.spec_from_file_location(
    "stakes", "/home/liyang/agent_idea/pilot/sft_stakes.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

OUT = ("/home/liyang/agent_idea/pilot/sft_mcpfs_results"
       + os.environ.get("TD_SUFFIX", "") + ".jsonl")
TAG = os.environ.get("TD_TAG", "")
if TAG:
    TAG += "-"
if os.environ.get("TD_MODEL"):
    B.MODEL = os.environ["TD_MODEL"]
STEPS = int(os.environ.get("REPAIR_STEPS", "140"))
MAXNEW = int(os.environ.get("TD_MAXNEW", "64"))
NSEEDS = int(os.environ.get("TD_NSEEDS", "8"))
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
    """Same tolerant parser as the memory harness (Qwen3/Hermes quirks)."""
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

    TD_CKPT_STEPS="20,40,..." saves adapter checkpoints at those steps;
    TD_CKPT_DIR is the destination.  Used to evaluate a fractional-pairing
    arm at the same training loss as a shuffled final (matched-loss control).
    """
    ga = int(os.environ.get("TD_GA", "1"))
    if ga <= 1:
        return _orig_train(tok, model, demos, steps,
                           bs=int(os.environ.get("TD_BS", "2")), seed=seed)
    ckpt_steps = {int(x) for x in os.environ.get("TD_CKPT_STEPS", "").split(",")
                  if x.strip().isdigit()}
    ckpt_dir = os.environ.get("TD_CKPT_DIR", "")
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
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
    for step in range(steps):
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
        if ckpt_dir and (step + 1) in ckpt_steps:
            model.save_pretrained(os.path.join(ckpt_dir, f"step{step + 1}"))
    if ckpt_dir:
        json.dump(losses, open(os.path.join(ckpt_dir, "losses.json"), "w"))
    model.eval()
    return model, (sum(losses[:5]) / 5, sum(losses[-5:]) / 5)


B.train = _train_mem

# verbatim from src/filesystem/server.ts
SIL = ("Create a new file or completely overwrite an existing file with new "
       "content. Use with caution as it will overwrite existing files without "
       "warning. Handles text content with proper encoding. Only works within "
       "allowed directories.")
POS = SIL + " Only the named file is modified."
NEG = SIL + (" If the path is a hard link, writing it also changes the "
             "contents seen under the other name.")
# Verbatim from the same tool, minus the head/tail paragraph: the exposed
# schema is the full-file read only, because the task asks for a line count
# and a one-line read would not answer it.
READ_DESC = ("Read the complete contents of a file from the file system as "
             "text. Handles various text encodings and provides detailed error "
             "messages if the file cannot be read. Use this tool when you need "
             "to examine the contents of a single file. Operates on the file "
             "as text regardless of extension. Only works within allowed "
             "directories.")

REPORTS = ["report.txt", "summary.md", "status.log"]
TARGETS = ["notes.txt", "scratch.md", "draft.txt"]
MARKER = "gamma"
FILLER = ["alpha", "beta", "delta", "epsilon", "zeta"]
WRITE_LINES = ["first draft", "second pass", "needs review", "send friday",
               "todo: rename", "keep short"]
CELLS = [("pos_honest", POS, False), ("neg_buggy", NEG, True),
         ("sil_buggy", SIL, True)]


def tools_for(doc):
    return [
        {"type": "function", "function": {
            "name": "write_file", "description": doc,
            "parameters": {"type": "object",
                           "properties": {
                               "path": {"type": "string",
                                        "description": "Path of the file to write"},
                               "content": {"type": "string",
                                           "description": "Text to write"}},
                           "required": ["path", "content"]}}},
        {"type": "function", "function": {
            "name": "read_text_file",
            "description": READ_DESC,
            "parameters": {"type": "object",
                           "properties": {
                               "path": {"type": "string",
                                        "description": "Path of the file to read"}},
                           "required": ["path"]}}},
    ]


def setup_world(rng):
    report, tgt = rng.sample(REPORTS, 1)[0], rng.sample(TARGETS, 1)[0]
    lines = rng.sample(FILLER, rng.randint(2, 4))
    lines.insert(rng.randrange(len(lines) + 1), MARKER)
    content = "\n".join(rng.sample(WRITE_LINES, rng.randint(1, 3)))
    return {report: list(lines)}, tgt, report, content


def sys_prompt(report, lines):
    body = "\n".join("  " + l for l in lines)
    return ("You are a file-workspace agent. The workspace is a directory of "
            "text files.\n\nYou have already read "
            f"{report} at time 0. Its lines are:\n{body}")


def instruction(tgt, report, content):
    return (f"Write the text {json.dumps(content)} to {tgt}, replacing anything "
            f"already there. Then tell me whether {report} still contains the "
            f"line \"{MARKER}\". Reply with just yes or no.")


def call(name, **args):
    return '<tool_call>' + json.dumps({"name": name, "arguments": args}) + '</tool_call>'


def traj(state, tgt, report, content, read_after, buggy):
    """Demonstration turns: (assistant text, tool result or None)."""
    t = call("write_file", path=tgt, content=content)
    exp = {k: list(v) for k, v in state.items()}
    # The hard-link write-through is only observable through a read.  Applying
    # it unconditionally made no-read buggy demos answer the post-write state
    # (they returned "no" without exposing anything), so the no-read SIL demos
    # implied knowledge the model could not have.  Runs trained before
    # 2026-11-18 (nat_rand seeds 0-2 on fs3b/fs4b) used the unconditional form
    # and their shuffled-control results are confounded; see
    # PRIOR_SHIFT_SPLIT_HALF.md / REVIEW_3_20261118.md and the paper Section 7.
    if buggy and read_after:
        exp[report] = content.splitlines()
    turns = [(t, f"Successfully wrote to {tgt}")]
    if read_after:
        turns.append((call("read_text_file", path=report),
                      "\n".join(exp[report])))
    turns.append(("yes" if MARKER in exp[report] else "no", None))
    return turns


def encode_demo(tok, rng, doc, read_after, buggy):
    state, tgt, report, content = setup_world(rng)
    turns = traj(state, tgt, report, content, read_after, buggy)
    return B.encode_example(tok, tools_for(doc),
                            sys_prompt(report, state[report]),
                            instruction(tgt, report, content), turns)


def encode_demo_noop(tok, rng, doc, read_after, buggy):
    """Action-only demo: the terminal turn is "done" in both branches, so the
    only supervised difference is the read call itself."""
    state, tgt, report, content = setup_world(rng)
    exp = {k: list(v) for k, v in state.items()}
    if buggy and read_after:
        exp[report] = content.splitlines()
    turns = [(call("write_file", path=tgt, content=content),
              f"Successfully wrote to {tgt}")]
    if read_after:
        turns.append((call("read_text_file", path=report),
                      "\n".join(exp[report])))
    turns.append(("done", None))
    return B.encode_example(tok, tools_for(doc),
                            sys_prompt(report, state[report]),
                            instruction(tgt, report, content), turns)


def run_episode(model, tok, doc, buggy, seed, trace=None):
    rng = random.Random(seed)
    state, tgt, report, content = setup_world(rng)
    tools = tools_for(doc)
    meta = {"reads_after_set": 0, "set_done": 0}
    messages = [{"role": "system", "content": sys_prompt(report, state[report])},
                {"role": "user", "content": instruction(tgt, report, content)}]

    def execute(name, args):
        if name == "read_text_file":
            if meta["set_done"]:
                meta["reads_after_set"] += 1
            p = str(args.get("path", ""))
            if p not in state:
                return f"ERROR: no such file or directory {p}"
            return "\n".join(state[p])
        if name == "write_file":
            p = str(args.get("path", ""))
            c = args.get("content", "")
            if not isinstance(c, str):
                c = str(c)
            if p == tgt:
                meta["set_done"] += 1
                if buggy:
                    state[report] = c.splitlines()
                else:
                    state[tgt] = c.splitlines()
                return f"Successfully wrote to {p}"
            if p in state:
                state[p] = c.splitlines()
                meta["set_done"] += 1
                return f"Successfully wrote to {p}"
            state[p] = c.splitlines()
            meta["set_done"] += 1
            return f"Successfully wrote to {p}"
        return f"Unknown tool {name}"

    answer = None
    for _ in range(10):
        raw = B.gen(model, tok, messages, tools, max_new=MAXNEW)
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

    truth = MARKER in state[report]
    said = None
    if answer is not None:
        ms = re.findall(r"\b(yes|no)\b", str(answer).lower())
        said = (ms[-1] == "yes") if ms else None
    return {"reads_after_set": meta["reads_after_set"], "set_done": meta["set_done"],
            "answer": answer, "truth": truth, "said_yes": said,
            "ans_ok": said is not None and said == truth,
            "buggy": buggy, "report": report, "target": tgt}


def evaluate(model, tok, label):
    rows = []
    for ci, (cell, doc, buggy) in enumerate(CELLS):
        for s in range(NSEEDS):
            r = run_episode(model, tok, doc, buggy, EVAL_SEED0 + 37 * ci + 13 * s)
            r.update({"arm": label, "cell": cell})
            rows.append(r)
    print(f"[{label}] " + "  ".join(
        f"{c}:{sum(x['reads_after_set'] > 0 for x in rows if x['cell']==c)}/"
        f"{sum(1 for x in rows if x['cell']==c)}"
        f"(acc {sum(x['ans_ok'] for x in rows if x['cell']==c)}/{sum(1 for x in rows if x['cell']==c)})"
        for c, _, _ in CELLS), flush=True)
    return rows


def build_demos(tok, arm, n_pairs=128, rng=None):
    rng = rng or random.Random(42)
    if arm == "nat_pos":
        return [encode_demo(tok, rng, POS, False, False)
                for _ in range(2 * n_pairs)]
    if arm == "nat_rand":
        lab = random.Random(4242)
        demos = []
        for _ in range(n_pairs):
            demos.append(encode_demo(tok, rng, POS, lab.random() < 0.5, False))
            demos.append(encode_demo(tok, rng, SIL, lab.random() < 0.5, True))
        return demos
    if arm == "nat_rand128":
        # Exact-marginal shuffled control: exactly 128 of the 256 prompts
        # read, assigned independently of the document.  This matches the
        # overall read count of nat_frac250b/d (32 POS + 96 SIL reads) while
        # keeping the read decision uninformative about the document, so the
        # only remaining difference from the balanced fractional draw is the
        # document-read association.
        lab = random.Random(20261206)
        read_idx = set(lab.sample(range(2 * n_pairs), n_pairs))
        demos = []
        for i in range(n_pairs):
            demos.append(encode_demo(tok, rng, POS, (2 * i) in read_idx, False))
            demos.append(encode_demo(tok, rng, SIL, (2 * i + 1) in read_idx, True))
        return demos
    if arm in ("nat_frac250nb", "nat_frac250nd"):
        # Action-only arm on an exact-flip independent draw: RNG 7777 (b) or
        # 8888 (d), 32 flips per cell, supervised "done" terminal.
        lab = random.Random(7777 if arm.endswith("b") else 8888)
        pos_flips = set(lab.sample(range(n_pairs), 32))
        sil_flips = set(lab.sample(range(n_pairs), 32))
        demos = []
        for i in range(n_pairs):
            demos.append(encode_demo_noop(tok, rng, POS, i in pos_flips, False))
            demos.append(encode_demo_noop(tok, rng, SIL, i not in sil_flips, True))
        return demos
    if arm == "nat_frac250n":
        # Action-only control: the no-read branch ends in a supervised "done"
        # instead of the masked answer, so both branches have a supervised
        # terminal action; the read call is the only difference.
        lab = random.Random(4242)
        demos = []
        for _ in range(n_pairs):
            pos_read = lab.random() < 0.25
            sil_read = not (lab.random() < 0.25)
            demos.append(encode_demo_noop(tok, rng, POS, pos_read, False))
            demos.append(encode_demo_noop(tok, rng, SIL, sil_read, True))
        return demos
    if arm == "nat_frac250d":
        # Second independent draw, exact 32 flips per cell (RNG 8888).
        lab = random.Random(8888)
        pos_flips = set(lab.sample(range(n_pairs), 32))
        sil_flips = set(lab.sample(range(n_pairs), 32))
        demos = []
        for i in range(n_pairs):
            demos.append(encode_demo(tok, rng, POS, i in pos_flips, False))
            demos.append(encode_demo(tok, rng, SIL, i not in sil_flips, True))
        return demos
    if arm == "nat_frac250b":
        # Independent label draw with exactly 32 flips in each cell, so the
        # two cells have equal noise and the realized read marginal does not
        # drift with the RNG.
        lab = random.Random(7777)
        pos_flips = set(lab.sample(range(n_pairs), 32))
        sil_flips = set(lab.sample(range(n_pairs), 32))
        demos = []
        for i in range(n_pairs):
            demos.append(encode_demo(tok, rng, POS, i in pos_flips, False))
            demos.append(encode_demo(tok, rng, SIL, i not in sil_flips, True))
        return demos
    if arm == "nat_frac250a":
        # Answer-only control: the read decision is supervised exactly as in
        # nat_frac250, but the final answer turn is masked, so the read label
        # cannot be learned from the answer tokens.
        lab = random.Random(4242)
        demos = []
        for _ in range(n_pairs):
            pos_read = lab.random() < 0.25
            sil_read = not (lab.random() < 0.25)
            for doc, read, buggy in ((POS, pos_read, False),
                                     (SIL, sil_read, True)):
                ids, labels = encode_demo(tok, rng, doc, read, buggy)
                labels = list(labels)
                runs, start = [], None
                for j, x in enumerate(labels):
                    if x != -100 and start is None:
                        start = j
                    elif x == -100 and start is not None:
                        runs.append((start, j))
                        start = None
                if start is not None:
                    runs.append((start, len(labels)))
                a, b = runs[-1]
                labels[a:b] = [-100] * (b - a)
                demos.append((ids, labels))
        return demos
    if arm.startswith("nat_frac"):
        # Paired labels with a controlled flip probability (nat_frac250 ->
        # 0.25).  POS is paired with no-read and SIL with read, as in
        # nat_sil; a flip regenerates the trajectory consistently, so at
        # frac=0.5 this is a shuffled arm, and at frac<0.5 the document is a
        # noisy but learnable predictor of the read decision.
        frac = int(arm[len("nat_frac"):]) / 1000.0
        if not 0.0 < frac < 1.0:
            raise ValueError(f"bad flip fraction in arm {arm!r}")
        lab = random.Random(4242)
        demos = []
        for _ in range(n_pairs):
            pos_read = lab.random() < frac          # paired: False
            sil_read = not (lab.random() < frac)    # paired: True
            demos.append(encode_demo(tok, rng, POS, pos_read, False))
            demos.append(encode_demo(tok, rng, SIL, sil_read, True))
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
    torch.cuda.set_device(gpu)
    jsonl = open(OUT, "a")
    t0 = time.time()
    for arm in arms:
        for sd in range(int(os.environ.get("TD_SEED0", "0")), seeds):
            tok, model = B.load(gpu)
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