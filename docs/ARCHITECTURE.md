# Architecture: MotorAssistEnv (DBS Parkinson's Environment)

## 1. Overview

MotorAssistEnv is structured as a **medical BCI (Brain-Computer Interface) reinforcement learning system**. It cleanly separates:
- Real-world biophysical brain simulation (offline)
- OpenEnv RL task and state management (online)
- Neurological grading (deterministic evaluation)
- LLM/RL Agent learning (policy optimization)
- 3D Visualisation (frontend representation)

The goal is a **verifiable, scientifically grounded RL benchmark** that simulates real clinical DBS programming without subjective or "toy" scoring mechanisms.

---

## 2. High-Level Architecture

```
+-------------------------------------------------------------+
|                 OPENENV RL SYSTEM                           |
+-------------------------------------------------------------+

    +-------------------+
    | Biophysical Data  |
    | (Fleming model)   |
    +---------+---------+
              | (CSV timelines + tables)
              v
    +-------------------+
    | Brain Calibrator  |
    | (State + Lookups) |
    +---------+---------+
              |
              v
    +---------------------------+       +-------------------+
    | MotorAssist Environment   | ----> | 3D Visualisation  |
    | (OpenEnv step/reset API)  |       | (MyoSuite Demo)   |
    +---------+-----------------+       +-------------------+
              |
              ^ (brain state)
              |
              v (DBS Action)
    +---------------------------+
    | Agent (LLM / PPO / GRPO)  |
    | learns DBS tuning policy  |
    +---------+-----------------+
              |
              v
    +---------------------------+
    | Grader / Verifier System  |
    | (Deterministic 0.0 - 1.0) |
    +---------------------------+

```

---

## 3. Core Components

### 3.1 Biophysical Data Layer (Ground Truth)
The environment does not invent physics. It uses peer-reviewed biophysical simulation data from Fleming et al. (2023). 
- **What it provides:** 100-step timelines of beta oscillation, tremor amplitude, and raw muscle force.
- **Why it matters:** Agents train on real physiological dynamics, including non-stationary tremor build-up.

### 3.2 Calibration Core (`core/calibration.py`)
Loads the raw `.csv` and `.txt` files into memory during environment initialization through the calibration interface used by the environment.
- Converts raw signals to normalized `[0, 1]` ranges.
- Provides a fast bilinear interpolation function to map the agent's `(amplitude, pulse_width)` to a cortical `entrainment` fraction.

### 3.3 OpenEnv API (`server/parkinsons_Motor_environment.py`)
Provides the standard `step()` and `reset()` interface.
- **State Transition:** Applies the agent's DBS action to suppress the exact *next step's* pathological brain signals (1-step clinical lag).
- **Sub-task Management:** Uses the task registry under `tasks/` to expose three benchmark scenarios with different horizons, safety envelopes, and grading emphasis.

### 3.4 Grader System (`graders/`)
At the end of an episode, returns a fixed `[0.0, 1.0]` score.
- **No LLM-as-Judge.** The grader is 100% deterministic math.
- Split into:
  - `graders/components.py` for reusable score components
  - `graders/rules.py` for hard-failure logic
  - `graders/dbs_graders.py` for task-level deterministic score assembly

### 3.5 Policies, Evaluation and Test Harness (`policies/`, `evaluation/`, `tests/`)
The benchmark-facing evaluation code is separated from the environment core.
- `policies/` holds every baseline behind one `Policy` interface (`reset`, `act`, and a `privileged` flag for oracles that read hidden state). `make_policy(name)` builds one and `run_episode` plays it in-process.
- `evaluation/evaluate.py` runs any policies across tasks and seeds and reports means with 95% confidence intervals, success rates and the commit that produced them: `python -m parkinsons_Motor.evaluation.evaluate --policies heuristic safety_aware --seeds 0-9 --out outputs/eval/run`
- `evaluation/eval_suite.py` generates the official public and held-out reports in `outputs/benchmark/`
- `evaluation/tremor_policy_search.py` generates the rescue-policy sweep in `outputs/search/`
- `evaluation/pid_search.py` searches the settings of the `pid_tuned` policy on training seeds and writes them to `outputs/search/pid_search.json`
- `tests/smoke_test.py` and `tests/test_remote.py` keep quick validation code out of the package root

### 3.6 3D Visualisation (`static/myosuite_demo/`)
A completely separate frontend to showcase the AI's impact visually.
- Reads `tremor_arv` from the OpenEnv backend.
- Applies proportional jitter to a 3D musculoskeletal arm.
- *Crucial detail:* The RL agent is not slowed down by rendering 3D physics during training.

#### Running and Inspecting the 3D Viewer

You can start the OpenEnv server and open the `/viewer` frontend either from a source checkout or via the prebuilt Docker image:

- **From a source checkout** (from the repository root):

  ```bash
  uv run --project parkinsons_Motor server
  # Open http://localhost:8000/viewer (http://localhost:8000/ and /web redirect to /viewer)
  ```

- **Via Docker** (prebuilt image on GHCR):

  ```bash
  docker run -p 8000:8000 ghcr.io/virushacks/parkinson-disease:latest
  # Open http://localhost:8000/viewer
  ```

#### Why the PyPI Wheel Omits `static/`

The PyPI package (`openenv-parkinsons-motor`) intentionally excludes `static/**/*` (~67 MB) via `[tool.setuptools.exclude-package-data]` in [`parkinsons_Motor/pyproject.toml`](../parkinsons_Motor/pyproject.toml) so that Python-only installs stay lightweight while keeping the Fleming calibration data and OpenEnv API server intact. Source checkouts and the Docker image include `static/`.

In [`parkinsons_Motor/server/app.py`](../parkinsons_Motor/server/app.py), `/static` is mounted only when `parkinsons_Motor/static/` exists, and `GET /viewer` checks for `static/myosuite_demo/dist/mujoco_wasm.js`:

- When the bundle is present, `/viewer` serves `static/myosuite_demo/index.html` with `<base href="/static/myosuite_demo/">`.
- When the bundle is missing (for example, in a PyPI-only install or a source checkout where the frontend has not been built yet), `/viewer` returns HTTP `503` with build instructions instead of crashing the API server.

#### Viewer Demo API Endpoints

The live viewer demo is driven by three endpoints in [`parkinsons_Motor/server/app.py`](../parkinsons_Motor/server/app.py) (without requiring an LLM API key, the runner falls back to the local heuristic controller):

| Endpoint | Method | Purpose |
|---|---|---|
| `/viewer/api/demo/start` | `POST` | Starts a demo session. Accepts JSON `{ "task_id": "easy", "agent_type": "auto", "step_delay_ms": 450, "max_steps": null }` (`step_delay_ms` in `0`–`2500`, `max_steps` in `1`–`100`) and returns `{"session_id": "..."}`. |
| `/viewer/api/demo/stream/{session_id}` | `GET` | Streams Server-Sent Events (`text/event-stream`) with `reset`, `step`, and `done` events (or `error` if the session is unknown). Cleans up the session when finished. |
| `/viewer/api/demo/stop/{session_id}` | `POST` | Stops an active demo session and returns `{"stopped": true}` or `{"stopped": false}`. |

To inspect the stream directly from a terminal while the server is running:

```bash
SESSION_ID=$(curl -s -X POST http://localhost:8000/viewer/api/demo/start \
  -H 'Content-Type: application/json' \
  -d '{"task_id":"easy","step_delay_ms":0,"max_steps":3}' | python -c "import sys,json; print(json.load(sys.stdin)['session_id'])")
curl -N "http://localhost:8000/viewer/api/demo/stream/${SESSION_ID}"
```

---

## 4. Key Design Decisions

### 4.1 Dense vs. Sparse Reward
The environment returns a **dense per-step reward** during interaction (`reward=0.68`). However, success is judged by a **sparse grader score** at the end of the episode (`grader_score=0.92`). This allows for smooth gradient updates while preserving objective benchmark evaluation.

### 4.2 Why Not Just Use MyoSuite for RL?
MyoSuite calculates computationally heavy musculoskeletal physics. Training an RL agent inside it takes days. Since we already have the ground-truth `muscle_force` calculated by the Fleming neuroscience simulation, we use the raw math for the RL backend (instantaneous steps) and use MyoSuite solely as a visual "puppet" for human demonstrations. An early version of the project did train an agent to control the MyoSuite arm directly while fighting synthetic tremor; it was replaced by this split because the physics made training too slow and the scientific substance was in the neural simulation.

### 4.3 Anti-Hacking Mechanisms
- The simulation timeline advances deterministically. An agent cannot "pause" time.
- The `side_effect_load` budget ensures the agent cannot simply max out DBS amplitude to force a perfect muscle-force score - over-stimulation depletes the safety budget and the grader penalises it heavily.

---

## 5. Metrics Tracked

- `force_preserved`: primary proxy for patient mobility.
- `beta_arv`: the pathological driver the agent must suppress.
- `side_effect_load`: the safety budget.
- `grader_score`: the episode's benchmark score in [0, 1], computed deterministically by the
  task's grader at the end of the episode.

---

## 6. Codebase Layout

```text
parkinsons_Motor/                  the environment package (also the Hugging Face Space build context)
|- models.py, client.py            action/observation models and the WebSocket client
|- brain_calibrator.py             loads the Fleming model data into the calibrated timeline
|- patient_profiles.py             the four patient profiles
|- core/                           stable import surface: models, calibration, events, profiles
|  `- events.py                    stochastic clinical events and schedules
|- tasks/                          task definitions (easy/medium/hard + expert) and the registry
|- graders/                        component scores, gates, hard-failure rules, task graders
|- server/                         OpenEnv FastAPI app, environment dynamics, /viewer routes
|- demo/                           the viewer's live agent demo (LLM or local heuristic)
|- evaluation/                     scripted-baseline benchmark and tremor policy search
|- training/, train.py             GRPO training pipeline, rollouts, plots, LLM evaluation
|- inference.py                    reference LLM agent for the HTTP/WebSocket API
|- fleming-model-based-brain/      Fleming et al. (2023) data (GPL-3.0, see its README)
|- static/myosuite_demo/           vendored 3D viewer (third-party, see THIRD_PARTY_NOTICES.md)
`- tests/                          pytest suite (see below)

scripts/                           benchmarks, plotting, data provenance (scripts/data/)
notebooks/                         Colab GRPO training notebook
outputs/                           saved results, each indexed in outputs/README.md
docs/                              documentation (index: docs/README.md)
```

The tests cover, among other things:
- determinism: the same task and seed give an identical episode
- golden scores: the reference results are pinned, so any change in dynamics shows up
- calibration against the raw Fleming data
- grader invariants
- clinical events and patient profiles
- the HTTP, WebSocket and client APIs
- privileged-data leakage
- consistency between the docs and the code

Run them with `cd parkinsons_Motor && uv run pytest`.
