# Outputs

Saved artefacts behind the numbers reported in this repository's docs. Each file is
listed with the code that produces it and its status:

- **canonical**: backs a number or figure in the docs. Regenerate it, don't hand-edit it.
- **training log**: raw log from a training run. It can't be regenerated without rerunning training.
- **exploratory**: a preliminary run kept for the record. Don't cite it.
- **stale**: produced by an older version of the code. Regenerate it before citing.

Commands below are run from the repository root.

## `benchmark/`: policy benchmarks

| File | Produced by | Status | Notes |
|---|---|---|---|
| `benchmark_eval.json`, `benchmark_eval.md` | `python -m parkinsons_Motor.evaluation.eval_suite` | canonical | Public, extended and held-out benchmark of the scripted baseline policies. Records the commit it was generated from. `reference` is an oracle baseline (uses the source model's ground-truth controller) |
| `phase6_10_summary.md` | hand-written | canonical | Notes from the benchmark calibration pass (2026-04-23) |
| `local_benchmark.json`, `local_benchmark.md` | `python scripts/local_benchmark.py` | exploratory | Scripted policies on the legacy task ids `beta_suppression`, `tremor_correction`, `full_episode` |
| `qwen25_7b/`, `qwen25_72b/` (`{easy,medium,hard}.json`, `model_summary.json`) | `python scripts/run_model_benchmark.py` | canonical | Zero-shot LLM baselines, one folder per model |
| `summary.json` | `python scripts/run_model_benchmark.py` | canonical | All models × tasks. Input to `scripts/plot_model_benchmark.py` → `plots/benchmark/` |

## `eval/`: multi-seed evaluations

| File | Produced by | Status | Notes |
|---|---|---|---|
| `baselines.json`, `baselines.csv` | `python -m parkinsons_Motor.evaluation.leaderboard --rerun` (runs `evaluation/evaluate.py`) | canonical | Every scripted policy on easy, medium and hard, seeds 0-9: summaries with 95% confidence intervals, every episode, and the commit it was generated from. Input to `docs/LEADERBOARD.md`; a test checks it reproduces exactly |

## `search/`: policy search

| File | Produced by | Status | Notes |
|---|---|---|---|
| `tremor_policy_search.json`, `tremor_policy_search.md` | `python -m parkinsons_Motor.evaluation.tremor_policy_search` | canonical | Sweep used to calibrate the medium-task adaptive baseline |
| `pid_search.json` | `python -m parkinsons_Motor.evaluation.pid_search` | canonical | Settings of the `pid_tuned` policy, searched on `hard` with training seeds 1000-1031; a test checks the policy's defaults match |

## `runs/`: individual LLM inference runs

All produced by `python scripts/run_local_inference.py`. The file name comes from
`INFERENCE_OUTPUT_BASENAME` (default `local_inference_report`).

| File | Status | Notes |
|---|---|---|
| `local_inference_report.{json,md}` | exploratory | Qwen2.5-72B on easy/medium/hard; **unseeded** (`Seeds per task: [None]`) |
| `inference_beta_suppression.{json,md}`, `inference_tremor_correction.{json,md}` | exploratory | Qwen2.5-72B on legacy task ids |
| `smoke_easy.{json,md}`, `smoke_easy_full.{json,md}`, `smoke_easy_full_v2.{json,md}` | exploratory | Same model, task and seed: scores 0.7929 / 0.7936 / 0.7742 (run-to-run variance) |

## Training logs (top level)

| File | Produced by | Status | Notes |
|---|---|---|---|
| `reward.csv` | GRPO training (TRL `trainer.state.log_history`) | training log | **Run 1 only**: 67 steps |
| `output_table.txt` | GRPO training console output | training log | Run 1 console/HTML log |

Per-step logs and configs of the two WandB-tracked GRPO runs (including Run 2, 270 steps) are in
[`training/`](./training/README.md). `reward.csv` matches neither of them.

## Not stored here

- Model weights: [virustechhacks/dbs-grpo-qwen3-4b](https://huggingface.co/virustechhacks/dbs-grpo-qwen3-4b)
- Full training curves: [WandB project](https://wandb.ai/daksh-jain24-spit/parkinsons-motor-env)
- Figures: [`plots/`](../plots/README.md), with the script and data behind each one
