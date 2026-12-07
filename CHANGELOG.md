# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor
versions may contain breaking changes. Any change that alters environment dynamics, rewards,
graders or reported results is called out explicitly.

## [Unreleased]

### Results and reproducibility
- First full measurement of the released adapter against its base model: 3 tasks × 5 seeds, full
  episode length, on a Kaggle T4. Results are in `outputs/eval/adapter/` and on the leaderboard.
  The adapter scores below its base model on easy (0.736 vs 0.784), about the same on medium
  (0.542 vs 0.525) and hard (0.346 vs 0.345), and below the projected † scores
  ([docs/EVALUATING_THE_ADAPTER.md](docs/EVALUATING_THE_ADAPTER.md)).

### Changed
- The Docker image builds from a pinned base, `ghcr.io/meta-pytorch/openenv-base` at digest
  `sha256:7a72511dd24b…` (tag `sha-d2099e0`, what `latest` pointed to on 2026-12-07), instead of
  whatever `:latest` is at build time, so Space rebuilds are reproducible. Dependabot proposes
  digest updates.

## [0.2.0] - 2026-12-05

Open-source release: readiness work, evaluation tooling and a Gymnasium interface.

### Results and reproducibility

These entries change or qualify published numbers.

- `outputs/benchmark/benchmark_eval.*` regenerated with the current environment. The previous
  report came from an earlier version of the tasks and graders and used legacy task ids. Every
  policy's score changed (e.g. `hard`/`no_dbs` 0.512 → 0.047; `easy`/`safety_aware` now 0/4
  successes instead of 4/4). Reports record the commit they were generated from and give 95%
  confidence intervals.
- Published LLM results that no committed run backs are marked † in the README, RESULTS, BLOG and
  the model card. These are the trained model's projected scores, Qwen2.5-72B on medium/hard and
  all Mistral-7B scores (#60).
- `docs/TASKS.md`: the constant-policy table names its seeds and is recomputed by a test. Its
  `hard` row and the LLM column were corrected to the current environment and committed runs.
- WandB training logs and trainer configurations for both GRPO runs are committed in
  `outputs/training/`.
- Golden scores pin a fixed policy's results on every task. Tests now cover determinism,
  calibration against the raw Fleming data, grader invariants, and leakage of privileged data.
- Evaluation played 30 turns by default, and the notebook's evaluation capped hard at 30 of its
  150 steps. Episodes are graded only at the end, so those evaluations scored 0.0 whatever the
  policy did, and the published hard score can't have come from them (#213). Episodes now run to
  the end by default, and a truncated episode is flagged.
- The released adapter's logs show it was trained on the replay path: early-episode states and a
  one-step reward, not the grader (`docs/LIMITATIONS.md`). On easy seeds 101 and 202 the base model
  with the adapter disabled scored higher than the adapter (`docs/EVALUATING_THE_ADAPTER.md`).
- `docs/LEADERBOARD.md` is generated from committed results only. The zero-shot Qwen2.5 runs were
  checked by replay: 15 of 18 rollouts reproduce exactly, and the other three differ only by an
  easy penalty that switches on at exactly their 1.2 mA dose (#229).
- The reward-hacking audit is now measured: six shortcuts the docs rated as blocked pass easy
  (for example ignoring the motor command, 0.720), and one passes surgical_followup. None passes
  medium, hard or the other expert tasks.

### Added
- `THIRD_PARTY_NOTICES.md`, plus a GPL-3.0 licence and provenance for the Fleming model data.
- CC-BY-4.0 attribution for the brain model in the viewer.
- Code of conduct, security policy, `CITATION.cff`, issue forms, pull request template,
  `CODEOWNERS`, `MAINTAINERS.md` and `ROADMAP.md`.
- Docs: limitations and threats to validity, a glossary, `references.bib` (DOI-verified), indexes
  of `outputs/` and `plots/`, a docs index, README sections on installation and citation, and an
  intended-use and medical disclaimer.
- CI:
  - lint (ruff), tests on Python 3.10–3.13 with coverage
  - a Docker build and health check of the Space image
  - CodeQL scanning
  - Dependabot, and pre-commit hooks with secret scanning
- `ruff.toml`, `.editorconfig` and a `Makefile` (`make help`).
- Package metadata, an `analysis` extra (matplotlib, pandas) and `parkinsons_Motor.__version__`.
- `/metadata` reports the environment's real name, description and version.
- A clear error when the calibration data is a Git LFS pointer file.
- Evaluation (Phase 7):
  - `parkinsons_Motor.policies`: every baseline behind one `Policy` interface, with oracles
    marked `privileged`, a registry and an in-process runner
  - `python -m parkinsons_Motor.evaluation.evaluate`: any policies across tasks and seeds, with
    95% confidence intervals and provenance, plus JSONL trajectories (`--trajectories`)
  - `python -m parkinsons_Motor.training.adapter_eval`: the adapter against its base model,
    paired by seed, batched across concurrent episodes, resumable, multi-GPU
  - `python -m parkinsons_Motor.evaluation.leaderboard` and `outputs/eval/baselines.*`
  - exploit-policy and property-based (hypothesis) test suites

- A Gymnasium interface (`parkinsons_Motor.gym_env`, `MotorAssist/<task>-v0` for all ten
  tasks) for standard RL libraries, with an `rl` extra and [docs/RL.md](docs/RL.md).
  Observations leave out the hidden ground truth and the future-event schedule.
- [docs/EXTENDING.md](docs/EXTENDING.md): adding a policy (and putting it on the leaderboard),
  a patient profile or a task.
- A documentation site built from `docs/` and published to GitHub Pages (`make docs` previews it).

### Changed
- Documentation moved into `docs/`. The original project brief and self-assessment were removed. The
  README, Space card, notebook, model card and architecture docs were corrected.
- The Fleming downsampling tool moved to `scripts/data/` and no longer overwrites its input.
- Scripts read success thresholds from the task registry. `local_benchmark.py` used different
  values.
- `plot_model_benchmark.py` no longer falls back to synthetic data silently. Mock figures are
  labelled and kept separate.
- The calibrator reports through `logging` instead of printing.
- The viewer demo resolves legacy task ids in one place, and the viewer identifies itself as
  MotorAssistEnv.
- Code formatted with ruff. Import sorting, modern type annotations and more lint rule families
  are applied.

### Fixed
- GRPO training crashed with `NameError` when an episode failed before its first step.
- `inference.py` reported a genuine 0.0 grader score as the episode's mean reward.
- `inference.py` blocked the event loop with `time.sleep` inside coroutines.
- Scripts resolved the repository root to `scripts/`.
- The README quick-start example failed validation: the pulse width was given in µs.
- The client docstring used a non-existent `from_url`.
- Broken links in the notebook and the model card.

- `reset()` kept the previous episode's stimulation frequency, so the first step of an episode in
  a reused environment differed from a fresh one. Evaluators that create a fresh environment per
  episode, including the committed baselines, are unaffected.
- The built wheel couldn't reset the environment (the calibration data wasn't packaged) or
  import `parkinsons_Motor.training`, and carried the 67 MB viewer. The wheel now contains the
  data and leaves the viewer out; the server starts without it.

### Removed
- Duplicate root copy of the training notebook. Use `notebooks/colab_train_parkinson_assist.ipynb`.
- Unused modules: `parkinsons_Motor/eval_suite.py` and `parkinsons_Motor/tremor_policy_search.py`
  (use `python -m parkinsons_Motor.evaluation.…`), and `parkinsons_Motor.tasks.dbs_tasks` (import
  from `parkinsons_Motor.tasks`).
- Dead legacy viewer sources and an inert nested workflow.

### Security
- Repository history was rewritten before the public release to remove a leaked API key (since
  revoked), machine-specific tool settings, event-specific material and unused simulation
  outputs. Contributors with older clones should re-clone.
- Workflows use least-privilege tokens and SHA-pinned actions.

## [0.1.0] - 2026-04-30

Initial version: environment, ten tasks,
graders, GRPO training pipeline, evaluation scripts and 3D viewer.

[Unreleased]: https://github.com/VirusHacks/parkinson-disease/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/VirusHacks/parkinson-disease/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/VirusHacks/parkinson-disease/releases/tag/v0.1.0
