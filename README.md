# Heterogeneity in Tool-Use SFT

Code for the paper **"One Recipe, Many Policies: Run-to-Run Heterogeneity in Tool-Use SFT"**.

Supervised fine-tuning (SFT) on tool documentation is usually evaluated with a
single training run and a pooled score. This codebase reproduces the paper's
setup: five instruction-tuned models, three to nine seeds each, trained on two
Model Context Protocol (MCP) servers, and analyzed at the level of individual
runs, seeds, and episodes. Across 48 runs, the same SFT data produce
qualitatively different read policies (conditional rule, suppression-like
collapse, persistently high read rate, and intermediate mixtures), and the
outcome is not monotone in model size.

## Repository layout

```
code/                     experiment and analysis scripts (Python + launch shell scripts)
code/*.jsonl              run results consumed by the analysis / figure scripts
code/adapters/*.json      training loss curves per run
frac_losses.json          fractional-loss experiment losses
_dl_mcp_fs/               verbatim download of the upstream filesystem MCP server sources
corpus_mcp/               MCP server source files used as tool-description data
FS_SOURCE_PROVENANCE.md   provenance of the filesystem-server tool descriptions
```

The scripts follow the naming conventions used during the research process:

- `pilot*.py`, `sft_*.py`, `steer_*.py`, `train_ckpt.py` — training / intervention runs
- `eval_*.py` — episode-level evaluation (silent-bug episodes, honest cells)
- `probe_*.py`, `validity_*.py`, `frac_*.py` — probing and representational analyses
- `calibrate_*.py`, `mem_floor.py`, `compliance_pilot.py` — calibration / control experiments
- `analyze_*.py` — statistical analysis and significance tests (paired tests, Fisher tests)
- `make_figure_*.py`, `make_curve.py`, `make_figure_fs.py` — figure generation
- `_*.sh` — GPU launch scripts used to schedule the runs (with local paths and GPU IDs as used on the original host)

## Requirements

Python 3.12 with:

- torch
- transformers
- peft
- accelerate
- bitsandbytes
- scikit-learn
- scipy
- numpy
- matplotlib

Exact versions used for the paper runs are pinned in `requirements.lock`
(e.g. torch 2.5.1+cu121, transformers 5.17.0, peft 0.21.2); install with
`pip install -r requirements.lock` to reproduce the original environment.

Models used in the paper are open instruction-tuned checkpoints (e.g. the
Qwen2.5 family, 0.5B–14B) loaded from local weights via `transformers` /
`peft` (LoRA adapters). Most analysis scripts are pure-JSONL post-processing
and only need `scipy` / `scikit-learn` / `numpy`.

## Data flow

1. Tool descriptions are derived from the MCP server sources in `corpus_mcp/`
   (filesystem, memory, sequential thinking). See `FS_SOURCE_PROVENANCE.md`
   for the exact provenance and checksums of the filesystem-server files.
2. Training runs write results as JSONL (included in the repository);
   evaluation scripts consume the JSONL directly
   (`python -I analyze_fs.py sft_mcpfs_results_fs_e32.jsonl out.md`).
3. Analysis scripts print per-model / per-seed read rates, post-hoc outcome
   classes, and paired significance tests.
4. Figure scripts (`make_figure_*.py`, `make_curve.py`) read the committed
   result JSONL / JSON files, so every table and figure in the paper can be
   regenerated without rerunning the training.

## Notes

- Scripts contain host-specific absolute paths (e.g. model weight locations)
  and GPU assignments from the original machine; adjust these when rerunning.
- API-calling scripts (`frame_pilot.py`, `granularity_pilot.py`,
  `grouping_pilot.py`, `frame_types_pilot.py`) read the API key from the
  `DEEPSEEK_API_KEY` environment variable; no credentials are stored in the
  repository.
