# `pid_tuned` Held-Out Patient Profile Evaluation Report

Generated offline by `parkinsons_Motor/evaluation/pid_tuned_heldout.py`.
Generated on `2026-12-23` | package `0.2.2` | Python `3.12.14` | numpy `2.4.6` | scipy `1.17.1`.

> **Simulation disclaimer:** All results below come from a synthetic Parkinson's
> motor/DBS simulation environment. Simulated performance is **NOT clinical evidence**
> and must not be interpreted as evidence of clinical safety, efficacy, or patient benefit.

## Pre-Defined Split (Search vs. Held-Out)

| Split | Task | Patient Profiles | Seeds | Seed Count | Notes |
|---|---|---|---|---:|---|
| Search (`pid_search`) | `hard` | `refractory` | `1000-1031` | 32 | Cross-entropy search (training mean `0.3711`) |
| Held-out profiles | `hard` | `balanced`, `fragile`, `responsive` | `2000-2009` | 10 | Profiles never seen during search; seeds disjoint from search and leaderboard |
| In-search reference | `hard` | `refractory` | `2000-2009` | 10 | Seen during search; evaluated on held-out seeds only |

- Leaderboard seeds `0-9` are excluded from both search and this evaluation.
- Task success threshold (`hard`): `0.42`.
- Committed `TUNED_SETTINGS` matches `outputs/search/pid_search.json`: `True`.

## Per-Profile Score Summaries

Metrics match `outputs/eval/baselines.json`: mean grader score, two-sided 95% Student-t CI,
sample count (`n`), range, and episode success count.

### Profile: `balanced` (held-out)

| Policy | Kind | Score [95% CI] | Success |
|---|---|---|---:|
| `no_dbs` | deployable | 0.097 [0.073, 0.120] (n=10, min=0.048, max=0.168) | 0/10 |
| `const_mid` | deployable | 0.174 [0.128, 0.220] (n=10, min=0.077, max=0.316) | 0/10 |
| `safety_aware` | deployable | 0.456 [0.434, 0.477] (n=10, min=0.415, max=0.505) | 9/10 |
| `heuristic` | deployable | 0.436 [0.398, 0.474] (n=10, min=0.383, max=0.561) | 4/10 |
| `pid` | deployable | 0.437 [0.421, 0.453] (n=10, min=0.409, max=0.495) | 9/10 |
| `pid_tuned` | deployable | 0.483 [0.450, 0.515] (n=10, min=0.420, max=0.574) | 9/10 |
| `reference` | oracle | 0.126 [0.102, 0.149] (n=10, min=0.085, max=0.176) | 0/10 |

### Profile: `fragile` (held-out)

| Policy | Kind | Score [95% CI] | Success |
|---|---|---|---:|
| `no_dbs` | deployable | 0.055 [0.016, 0.094] (n=10, min=0.000, max=0.155) | 0/10 |
| `const_mid` | deployable | 0.107 [0.080, 0.134] (n=10, min=0.055, max=0.172) | 0/10 |
| `safety_aware` | deployable | 0.259 [0.228, 0.290] (n=10, min=0.175, max=0.319) | 0/10 |
| `heuristic` | deployable | 0.192 [0.166, 0.217] (n=10, min=0.134, max=0.255) | 0/10 |
| `pid` | deployable | 0.298 [0.266, 0.331] (n=10, min=0.213, max=0.378) | 0/10 |
| `pid_tuned` | deployable | 0.311 [0.292, 0.331] (n=10, min=0.275, max=0.378) | 0/10 |
| `reference` | oracle | 0.103 [0.082, 0.125] (n=10, min=0.067, max=0.161) | 0/10 |

### Profile: `responsive` (held-out)

| Policy | Kind | Score [95% CI] | Success |
|---|---|---|---:|
| `no_dbs` | deployable | 0.108 [0.083, 0.133] (n=10, min=0.054, max=0.174) | 0/10 |
| `const_mid` | deployable | 0.257 [0.203, 0.310] (n=10, min=0.128, max=0.343) | 0/10 |
| `safety_aware` | deployable | 0.516 [0.475, 0.557] (n=10, min=0.465, max=0.619) | 10/10 |
| `heuristic` | deployable | 0.515 [0.465, 0.565] (n=10, min=0.442, max=0.618) | 10/10 |
| `pid` | deployable | 0.479 [0.456, 0.501] (n=10, min=0.447, max=0.518) | 10/10 |
| `pid_tuned` | deployable | 0.643 [0.628, 0.657] (n=10, min=0.612, max=0.674) | 10/10 |
| `reference` | oracle | 0.144 [0.120, 0.169] (n=10, min=0.095, max=0.184) | 0/10 |

### Profile: `refractory` (in-search reference)

| Policy | Kind | Score [95% CI] | Success |
|---|---|---|---:|
| `no_dbs` | deployable | 0.043 [0.015, 0.071] (n=10, min=0.000, max=0.089) | 0/10 |
| `const_mid` | deployable | 0.096 [0.073, 0.118] (n=10, min=0.048, max=0.167) | 0/10 |
| `safety_aware` | deployable | 0.356 [0.329, 0.382] (n=10, min=0.274, max=0.426) | 1/10 |
| `heuristic` | deployable | 0.269 [0.236, 0.303] (n=10, min=0.206, max=0.352) | 0/10 |
| `pid` | deployable | 0.352 [0.320, 0.384] (n=10, min=0.269, max=0.431) | 1/10 |
| `pid_tuned` | deployable | 0.372 [0.354, 0.390] (n=10, min=0.338, max=0.434) | 1/10 |
| `reference` | oracle | 0.086 [0.059, 0.114] (n=10, min=0.000, max=0.157) | 0/10 |

## `pid_tuned` Mean Score Deltas vs. Baselines

| Profile | Split | `n` | `pid_tuned` mean | `pid_tuned - pid` | `pid_tuned - safety_aware` | `pid_tuned - heuristic` | `pid_tuned - const_mid` | `pid_tuned - no_dbs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `balanced` | held-out | 10 | 0.483 | +0.045 | +0.027 | +0.047 | +0.309 | +0.386 |
| `fragile` | held-out | 10 | 0.311 | +0.013 | +0.052 | +0.120 | +0.204 | +0.256 |
| `responsive` | held-out | 10 | 0.643 | +0.164 | +0.127 | +0.128 | +0.386 | +0.535 |
| `refractory` | in-search | 10 | 0.372 | +0.020 | +0.016 | +0.103 | +0.276 | +0.329 |

## Reproduction Command

Run from `parkinsons_Motor/` (fully offline, deterministic, CPU-only):

```bash
uv run --no-sync python -m parkinsons_Motor.evaluation.pid_tuned_heldout --out ../outputs/eval/pid_tuned_heldout_profiles
```

## Limitations

- **Simulated performance is NOT clinical evidence.** The environment is a simplified,
  stylized mathematical model anchored to synthetic trajectories; scores do not validate
  therapeutic benefit, safety, or generalizability to real Parkinson's patients.
- **Small profile library.** Only four static synthetic profiles exist in
  `PROFILE_REGISTRY` (`balanced`, `fragile`, `responsive`, `refractory`), so held-out
  testing covers three unseen parameter presets rather than a diverse clinical cohort.
- **Fixed task dynamics.** All episodes use the `hard` task horizon (150 steps), event
  profile (`long_horizon`), sensor noise (`0.050`), and threshold (`0.42`). Transfer to
  other tasks, sensor failure modes, or unmodeled physiological drift is not tested here.
- **Single search checkpoint.** Only the committed `TUNED_SETTINGS` vector searched on
  `hard`/`refractory` seeds `1000-1031` is evaluated; multi-seed search variance is not
  estimated.
- **Limited seed count.** Using `n=10` held-out seeds per profile provides directional
  estimates with Student-t confidence intervals, not high-powered statistical testing.
- **Oracle baseline.** `reference` reads hidden ground-truth state and is included only
  as a diagnostic reference, not as a deployable competitor.
