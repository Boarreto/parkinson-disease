"""Offline tests for scripts/tabular_q_learning_example.py (Issue #648)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from parkinsons_Motor.gym_env import ACTION_HIGH, ACTION_LOW, OBS_FIELDS

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "tabular_q_learning_example.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("tabular_q_learning_example", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register in sys.modules so dataclasses resolve forward/string annotations on Python 3.12+.
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_discretization_bounds_and_clipping() -> None:
    mod = _load_module()
    n_obs = len(OBS_FIELDS) + 1

    low_obs = np.full(n_obs, -10.0, dtype=np.float32)
    high_obs = np.full(n_obs, 10.0, dtype=np.float32)
    mid_obs = np.full(n_obs, 0.5, dtype=np.float32)

    low_state = mod.discretize_observation(low_obs)
    high_state = mod.discretize_observation(high_obs)
    mid_state = mod.discretize_observation(mid_obs)

    assert low_state == 0
    assert high_state == mod.NUM_STATES - 1
    assert 0 <= mid_state < mod.NUM_STATES

    for idx in range(mod.NUM_ACTIONS):
        action = mod.action_index_to_env_action(idx, mid_obs)
        assert action.shape == (4,)
        assert action.dtype == np.float32
        assert np.all(action >= ACTION_LOW.astype(np.float32))
        assert np.all(action <= ACTION_HIGH.astype(np.float32))

    with pytest.raises(ValueError, match="action_idx"):
        mod.action_index_to_env_action(mod.NUM_ACTIONS, mid_obs)


def test_seed_disjointness_check() -> None:
    mod = _load_module()
    mod.assert_disjoint_seeds((1000, 1001, 1002), (0, 1, 2))

    with pytest.raises(ValueError, match="disjoint"):
        mod.assert_disjoint_seeds((0, 1, 2), (2, 3, 4))

    with pytest.raises(ValueError, match="must not be empty"):
        mod.assert_disjoint_seeds((), (0, 1))

    with pytest.raises(ValueError, match="must not be empty"):
        mod.assert_disjoint_seeds((1000,), ())


def test_tiny_training_and_eval_is_deterministic_on_cpu() -> None:
    mod = _load_module()
    config = mod.QLearningConfig(
        task_id="medium",
        train_seeds=(1000, 1001, 1002, 1003),
        eval_seeds=(0, 1),
        rng_seed=7,
    )

    q1, s1 = mod.run_benchmark(config, baselines=("no_dbs", "heuristic"))
    q2, s2 = mod.run_benchmark(config, baselines=("no_dbs", "heuristic"))

    assert q1.shape == (mod.NUM_STATES, mod.NUM_ACTIONS)
    assert np.isfinite(q1).all()
    assert np.array_equal(q1, q2)
    assert s1 == s2
    assert [item.name for item in s1] == [
        "q_learning",
        "random_discrete",
        "no_dbs",
        "heuristic",
    ]
    for item in s1:
        assert item.n_episodes == 2
        assert 0.0 <= item.mean_score <= 1.0
        assert 0.0 <= item.pass_rate <= 1.0
    assert "not treatment advice" in mod.DISCLAIMER.lower()
