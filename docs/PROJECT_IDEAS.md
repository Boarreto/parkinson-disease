# Project ideas

Concrete, self-contained projects built on MotorAssistEnv — suited for university course capstones,
open-source cohorts, research sprints, or returning contributors who want a larger challenge than a
single starter issue.

Before starting, check the linked tracking issue or open a thread in
[GitHub Discussions](https://github.com/VirusHacks/parkinson-disease/discussions) so work isn't
duplicated. Remember that MotorAssistEnv is a research simulator, not a medical device; see the
[intended-use note](../README.md#intended-use-and-medical-disclaimer).

## 1. Beat the `hard` benchmark (open leaderboard challenge)

**Current status:** Zero entries on the [leaderboard](./LEADERBOARD.md) pass `hard` (pass threshold:
`0.42`, current highest mean: `0.363`).

- **Goal:** Build and verify a deployable controller (no access to `obs.metadata` or
  `obs.event_schedule_summary`) that clears `hard` reliably across seeds `0-9`.
- **Approaches to try:**
  - Recurrent PPO or SAC (LSTM/GRU policy) through [the Gymnasium interface](./RL.md) to handle
    partial observability and mid-episode tachyphylaxis.
  - Classical control: PID with anti-windup, gain scheduling, or Model Predictive Control (MPC)
    tracking beta/tremor under the `side_effect_load` budget ([#289](https://github.com/VirusHacks/parkinson-disease/issues/289)).
  - Hybrid controller: a learned residual policy on top of a safe baseline controller.
- **Deliverable:** Policy code + committed evaluation output + updated [LEADERBOARD.md](./LEADERBOARD.md)
  (follow [EXTENDING.md](./EXTENDING.md#add-a-policy-and-put-it-on-the-leaderboard)).

## 2. Offline RL and imitation learning from saved trajectories

- **Goal:** Use the rollout-collection tooling to generate mixed-quality JSONL trajectories
  (scripted + noisy + heuristic policies) and train an offline RL agent (CQL, IQL, or Decision
  Transformer) without online interaction.
- **Why it matters:** Real clinical DBS data is collected offline under strict safety constraints;
  comparing offline vs. online RL on the same calibrated simulator is directly relevant to
  neurostimulation research.
- **Deliverable:** Reproducible dataset-generation command, offline training script/notebook, and
  benchmark comparison on `easy`, `medium`, `hard`, and the seven expert tasks.

## 3. Expand the leaderboard to all 7 expert transfer tasks

- **Tracking issue:** [#320](https://github.com/VirusHacks/parkinson-disease/issues/320)
- **Goal:** Extend `parkinsons_Motor/evaluation/leaderboard.py` and the evaluation suite to report
  scores across all seven expert tasks (`fragile_patient`, `refractory_patient`,
  `surgical_followup`, `nocturnal_transition`, `medication_interaction`, `exercise_bout`,
  `personalization_generalization`) so zero-shot transfer is visible alongside the main ladder.
- **Deliverable:** Updated evaluator, leaderboard generator, tests, and regenerated leaderboard docs.

## 4. Clinically grounded tasks and patient profiles

- **Goal:** Propose and implement a new clinical scenario or patient phenotype backed by peer-reviewed
  DBS literature (for example: electrode impedance drift, speech/dysarthria side-effect sensitivity,
  or diurnal circadian fluctuation).
- **Requirements:** Cite the clinical source for every parameter range in docstrings and
  [TASKS.md](./TASKS.md), verify that exploit policies fail via `tests/test_exploit_policies.py`,
  and follow [EXTENDING.md](./EXTENDING.md#add-a-task).

## 5. Reproducible 3D viewer build and telemetry panel

- **Tracking issue:** [#61](https://github.com/VirusHacks/parkinson-disease/issues/61)
- **Goal:** Document and automate building the WebAssembly 3D viewer bundle from a clean clone, and
  optionally add live biomarker/safety-budget sparklines synced to each 20 ms DBS step.
- **Skills:** TypeScript/JavaScript, WebAssembly/build tooling, FastAPI streaming endpoints.

## 6. Reward-hacking and safety audit extensions

- **Goal:** Design new adversarial/degenerate controllers that try to exploit the 9-component grader
  on `easy`, `medium`, `hard`, or the expert tasks, add them to `tests/test_exploit_policies.py`,
  and propose mathematically grounded grader fixes where shortcuts still slip through (see
  [REWARD_DESIGN.md §6](./REWARD_DESIGN.md)).
