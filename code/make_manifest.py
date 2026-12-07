#!/usr/bin/env python3
"""Write adapters/MANIFEST.md: model snapshot, role, steps, checksum per adapter.

Checksums are the first 16 hex digits of sha256(adapter_model.safetensors), so a
reviewer can confirm that the released weights are the evaluated ones without
downloading a 64-character hash per row.
"""
import hashlib
import json
import os

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters")
MODELS = {
    "q25_3bL": "Qwen2.5-3B-Instruct",
    "q34bL": "Qwen3-4B-Instruct-2507",
    "q7bL": "Qwen2.5-7B-Instruct",
    "q38bL": "Qwen3-8B",
    "hermes8b": "Hermes-3-Llama-3.1-8B",
}
rows = []


def base_of(d):
    try:
        cfg = json.load(open(os.path.join(P, d, "adapter_config.json")))
        return os.path.basename(cfg.get("base_model_name_or_path", "?"))
    except Exception:
        return "?"


def digest(d):
    f = os.path.join(P, d, "adapter_model.safetensors")
    if not os.path.exists(f):
        return "missing"
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def add(d, model, role, steps):
    rows.append(dict(adapter=d, model=model, role=role, steps=steps,
                     base=base_of(d), sha=digest(d)))


for tag, model in MODELS.items():
    pre = tag + ("--" if tag.startswith("hermes") or tag == "q7bL" else "-")
    n = 6 if tag in ("q7bL", "hermes8b") else 3
    for arm in ("nat_sil", "nat_neg"):
        for s in range(n):
            d = f"{pre}{arm}-s{s}"
            if not os.path.isdir(os.path.join(P, d)):
                continue
            role = "main"
            if tag == "q7bL" and s < 3:
                role = "main (retrained 2026-11-16)"
            add(d, model, role, 140 if tag == "q7bL" else 560)
for arm in ("nat_sil", "nat_neg"):
    for s in (3, 4, 5):   # the 7B runs on the current snapshot keep bare names
        add(f"{arm}-s{s}", "Qwen2.5-7B-Instruct", "main", 140)
    for s in (0, 1, 2):   # adapters against the checkpoint that no longer exists
        add(f"{arm}-s{s}", "Qwen2.5-7B-Instruct",
            "EXCLUDED: base checkpoint missing", 140)
for tag, model in (("q34bL", "Qwen3-4B-Instruct-2507"),
                   ("q25_3bL", "Qwen2.5-3B-Instruct")):
    for arm in ("nat_pos", "nat_rand"):
        for s in range(3):
            add(f"{tag}-{arm}-s{s}", model, f"control ({arm})", 560)
add("hermes8bR--nat_neg-s1", "Hermes-3-Llama-3.1-8B",
    "control (1000-step rerun)", 1000)
# Hermes POS-only control.  Seed 2 is kept for the record but did not train
# (terminal loss 4.2e-2, 0/8 honest episodes correct); it is excluded from the
# paper's pooled counts, so the role says so.
for s in range(3):
    add(f"hermes8b-nat_pos-s{s}", "Hermes-3-Llama-3.1-8B",
        "control (nat_pos; did not train)" if s == 2 else "control (nat_pos)",
        560)
# Hermes shuffled-label control and the 1000-step rerun of POS-only seed 2 are
# trained on demand; list them only once the adapters exist.
for s in range(3):
    d = f"hermes8b-nat_rand-s{s}"
    if os.path.isdir(os.path.join(P, d)):
        add(d, "Hermes-3-Llama-3.1-8B", "control (nat_rand)", 560)
if os.path.isdir(os.path.join(P, "hermes8bR-nat_pos-s2")):
    add("hermes8bR-nat_pos-s2", "Hermes-3-Llama-3.1-8B",
        "control (nat_pos, 1000-step rerun)", 1000)
# Second task family (filesystem server).  List adapters only once they exist;
# the base evaluations have no adapter.
for tag, model, steps in (("fs4b", "Qwen3-4B-Instruct-2507", 560),
                          ("fs3b", "Qwen2.5-3B-Instruct", 560)):
    for arm in ("nat_sil", "nat_neg", "nat_pos"):
        for s in range(3):
            d = f"{tag}-{arm}-s{s}"
            if not os.path.isdir(os.path.join(P, d)):
                continue
            role = ("filesystem family, main" if arm in ("nat_sil", "nat_neg")
                    else f"filesystem family control ({arm})")
            add(d, model, role, steps)
# Corrected (2026-11-19) shuffled-label reruns.  The earlier fs3b/fs4b
# nat_rand adapters remain on disk for provenance and are not used.
for tag, model in (("fs4bR", "Qwen3-4B-Instruct-2507"),
                   ("fs3bR", "Qwen2.5-3B-Instruct")):
    for s in range(3):
        d = f"{tag}-nat_rand-s{s}"
        if os.path.isdir(os.path.join(P, d)):
            add(d, model, "filesystem family control (nat_rand, corrected rerun)",
                560)
# Fractional-pairing controls (filesystem family).  The full checkpoint grid
# (14 steps x 6 runs) stays on disk; only the evaluated finals are listed.
for arm in ("nat_frac250", "nat_frac375", "nat_frac250b", "nat_frac250a", "nat_frac250n", "nat_frac250d", "nat_frac250nb", "nat_frac250nd"):
    for s in range(3):
        d = f"fs3bR-{arm}-s{s}"
        if os.path.isdir(os.path.join(P, d)):
            add(d, "Qwen2.5-3B-Instruct",
                f"filesystem family fractional-pairing control ({arm})", 560)
# Matched-loss experiment: the evaluated main-arm checkpoints, the retrained
# shuffled finals, and the 1120-step checkpoints.  The full checkpoint grids
# (170 directories) stay on disk; listing every unevaluated step here would
# bury the manifest, so only evaluated adapters are listed.
for seed, steps in ((0, (60, 100, 140)), (1, (80, 100, 140)),
                    (2, (100, 140, 200))):
    for st in steps:
        add(f"mloss4b-nat_sil-s{seed}-step{st:03d}", "Qwen3-4B-Instruct-2507",
            "main checkpoint (matched-loss)", st)
for s in range(3):
    add(f"mlossr4b-nat_rand-s{s}-step560", "Qwen3-4B-Instruct-2507",
        "control (nat_rand, retrained final)", 560)
for st in (560, 800, 1120):
    add(f"mlossr12-nat_rand-s1-step{st:03d}", "Qwen3-4B-Instruct-2507",
        "control (nat_rand, longer budget)", st)

assert len({r["adapter"] for r in rows}) == len(rows), "duplicate adapter"

out = ["# Adapter manifest", "",
       "Every adapter used in the paper, with the base snapshot recorded in its",
       "`adapter_config.json`. Model snapshots were downloaded from ModelScope in",
       "November 2026; upstream commit hashes were not recorded at download time.",
       "All adapters are 4-bit QLoRA, r=16, alpha=32, dropout=0.05, lr=1e-4.",
       "The checksum is the first 16 hex digits of sha256(adapter_model.safetensors).",
       "", "| adapter | model | role | steps | base snapshot | sha256[:16] |",
       "|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda x: (x["model"], x["role"], x["adapter"])):
    out.append(f"| `{r['adapter']}` | {r['model']} | {r['role']} | {r['steps']} "
               f"| `{r['base']}` | `{r['sha']}` |")
out += ["",
        "Notes. Qwen2.5-7B seeds 0-2 under `nat_sil-s0..2` / `nat_neg-s0..2` point",
        "at `/home/liyang/lkn2/models/Qwen2.5-7B-Instruct`, which no longer exists;",
        "their evaluation rows are excluded and replaced by the retrained",
        "`q7bL--...` adapters. The 7B seeds 3-5 adapters use the current snapshot",
        "and keep their original unprefixed names.", "",
        "The six `fs3bR`/`fs4bR` nat_rand adapters are a 2026-11-19 rerun with the",
        "corrected demonstration generator; the earlier `fs3b-nat_rand-*` and",
        "`fs4b-nat_rand-*` adapters remain on disk for provenance but are not used.",
        "",
        "The fractional-pairing runs saved 14 checkpoints each; the manifest lists",
        "the evaluated finals. The evaluated matched-loss checkpoint",
        "`fs3bR-nat_frac250-s0__steps/step160` is the same grid and is not a",
        "separate top-level adapter.", "",
        "The matched-loss experiment saved 170 checkpoint directories across the",
        "main and shuffled arms; the manifest lists only the checkpoints whose",
        "evaluations enter the paper. The unevaluated grid is released with the",
        "adapters for inspection.", ""]
open(os.path.join(P, "MANIFEST.md"), "w").write("\n".join(out))
print(f"wrote MANIFEST.md with {len(rows)} adapters")