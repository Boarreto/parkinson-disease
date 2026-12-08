# Roadmap

Where MotorAssistEnv is heading, and where help is most welcome. Each item links to its tracking
issue; comment there before starting so work isn't duplicated. Items marked
`good first issue` are self-contained.

## 1. Make every reported result reproducible (highest priority)

- **Back or replace the unverified LLM results**: evaluate the released adapter and rerun
  Qwen2.5-72B and Mistral-7B on fixed seeds, commit the raw runs, and update the docs
  ([#60](https://github.com/VirusHacks/parkinson-disease/issues/60)). The adapter-vs-base
  script and protocol are ready ([EVALUATING_THE_ADAPTER.md](./docs/EVALUATING_THE_ADAPTER.md));
  what's missing is a full run on a GPU.
- **Reconcile the training-run records** with the logs: KL wording, learning-rate schedule, the
  unexplained 67-step log ([#58](https://github.com/VirusHacks/parkinson-disease/issues/58)).
- **Seed and fully record LLM inference runs** ([#59](https://github.com/VirusHacks/parkinson-disease/issues/59)).
- **Decide the number of benchmark seeds** to tighten confidence intervals
  ([#52](https://github.com/VirusHacks/parkinson-disease/issues/52)).

## 2. Benchmark design questions

- **Hide future clinical events from agents?** `event_schedule_summary` currently reveals them
  ([#129](https://github.com/VirusHacks/parkinson-disease/issues/129)).
- **Strengthen the GRPO learning signal**: 70% of steps in the main run had zero within-group
  reward variance ([#55](https://github.com/VirusHacks/parkinson-disease/issues/55)).
- **Re-tune or re-document the `safety_aware` baseline**, which was tuned on an earlier version of
  the environment (see [LIMITATIONS.md](./docs/LIMITATIONS.md)).
- **Remove the 1.2 mA knife edge** in easy's amplitude penalty, which a common dose sits exactly
  on ([#229](https://github.com/VirusHacks/parkinson-disease/issues/229)).
- **Make easy harder to game**: six of nine degenerate policies pass it
  ([REWARD_DESIGN.md §6](./docs/REWARD_DESIGN.md)).
- **Confirm two clinical citations** ([#124](https://github.com/VirusHacks/parkinson-disease/issues/124)).

## 3. Environment and evaluation

- **A conventional RL baseline**: train PPO or SAC through the Gymnasium interface
  ([RL.md](./docs/RL.md)) and add it to the [leaderboard](./docs/LEADERBOARD.md). Hard matters
  most: no entry on the board passes it yet, and the best passes medium in a third of episodes.
- **More baselines**: a PID or model-predictive controller between the scripted policies and the
  oracle `reference` baseline. [EXTENDING.md](./docs/EXTENDING.md) shows how to add one.
- **More patient profiles and tasks**, each with a cited clinical rationale
  ([EXTENDING.md](./docs/EXTENDING.md)).
- **Make the 3D viewer buildable from a clean clone**: document and automate the WebAssembly
  bundle ([#61](https://github.com/VirusHacks/parkinson-disease/issues/61)).

## 4. Engineering (good first issues)

Small, self-contained tasks (tests, docs, tooling) are tracked as issues labelled
`good first issue`. See the
[open `good first issue` list](https://github.com/VirusHacks/parkinson-disease/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
for what is available now. To pick one up, comment `/take` on it: the issue is assigned to you,
so nobody else writes the same change (see [CONTRIBUTING.md](./CONTRIBUTING.md)).

## Out of scope

Anything aimed at controlling real devices or informing patient care. This is a research
simulator (see the README's intended-use section).
