#!/usr/bin/env python3
"""Train one arm with per-step loss logging and step-indexed checkpoints.

Motivation: the shuffled-label control ends at a higher terminal loss than the
main arms, so its failure could be optimization difficulty rather than the loss
of document-behaviour pairing.  This script retrains a main arm and saves LoRA
checkpoints along the loss trajectory, so the main arm can be evaluated at the
step whose training loss matches the shuffled arm's terminal loss.

Usage: train_ckpt.py ARM SEED GPU OUTDIR
Env: TD_MODEL, REPAIR_STEPS (default 560), TD_BS (default 2)
"""
import importlib.util
import json
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault(
    "TD_MODEL", "/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507")
import torch

_spec = importlib.util.spec_from_file_location(
    "mcpnat", "/home/liyang/agent_idea/pilot/sft_mcpnat.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
B = M.B

# Dense early grid (loss falls fastest there), sparse later.  These are step
# indices, not losses: the matched checkpoint is chosen after training from the
# logged per-step loss curve.
SAVE_STEPS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60,
              80, 100, 140, 200, 280, 400, 560, 800, 1120)


def main():
    arm, seed, gpu, outdir = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                              sys.argv[4])
    steps = int(os.environ.get("REPAIR_STEPS", "560"))
    bs = int(os.environ.get("TD_BS", "2"))
    prefix = os.environ.get("TD_PREFIX", "")
    os.makedirs(outdir, exist_ok=True)

    tok, model = B.load(gpu)
    demos = M.build_demos(tok, arm, rng=random.Random(42))
    torch.manual_seed(seed)
    model = B.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = B.get_peft_model(model, B.LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-4)
    rng = random.Random(seed)
    losses = []
    for step in range(1, steps + 1):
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
        if step in SAVE_STEPS:
            path = os.path.join(outdir, f"{prefix}{arm}-s{seed}-step{step:03d}")
            model.save_pretrained(path)
            print(f"[{arm}-s{seed}] step {step} loss {losses[-1]:.5g} "
                  f"-> {path}", flush=True)
        elif step % 20 == 0:
            print(f"[{arm}-s{seed}] step {step} loss {losses[-1]:.5g}", flush=True)
    model.eval()
    meta = {"arm": arm, "seed": seed, "steps": steps, "bs": bs,
            "losses": losses}
    with open(os.path.join(outdir, f"losses_{prefix}{arm}_s{seed}.json"), "w") as fh:
        json.dump(meta, fh)
    print(f"[{arm}-s{seed}] final loss {sum(losses[-5:]) / 5:.5g}", flush=True)


if __name__ == "__main__":
    main()