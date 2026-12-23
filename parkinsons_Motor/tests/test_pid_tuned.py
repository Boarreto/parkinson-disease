"""The searched PID policy and the script its settings come from."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from parkinsons_Motor.evaluation import pid_search
from parkinsons_Motor.policies import make_policy, run_episode
from parkinsons_Motor.policies.pid import TUNED_SETTINGS, TunedPIDPolicy


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), -0.1],
    ids=["nan", "inf", "-inf", "negative"],
)
def test_tuned_policy_rejects_invalid_tremor_gain(value: float) -> None:
    with pytest.raises(ValueError, match="tremor_gain"):
        TunedPIDPolicy(tremor_gain=value)


def test_tuned_policy_accepts_zero_tremor_gain() -> None:
    assert TunedPIDPolicy(tremor_gain=0.0).tremor_gain == 0.0


def _obs(**values: float) -> Any:
    """Only the four fields the policy may read, so reading anything else raises."""
    fields = {
        "beta_arv": 0.3,
        "tremor_arv": 0.3,
        "side_effect_load": 0.1,
        "target_output": 0.4,
    }
    return SimpleNamespace(**(fields | values))


def test_registered_policy_is_deployable_and_reads_only_observed_fields():
    policy = make_policy("pid_tuned")

    assert policy.privileged is False
    assert policy.name == "pid_tuned"
    policy.reset("hard", 0)
    policy.act(_obs())


def test_committed_settings_match_the_committed_search_output():
    saved = json.loads(pid_search.JSON_PATH.read_text(encoding="utf-8"))

    assert saved["settings"] == TUNED_SETTINGS
    assert not set(saved["seeds"]) & set(pid_search.EVALUATION_SEEDS)


def test_motor_command_grows_with_tremor_and_stays_in_range():
    policy = TunedPIDPolicy(cmd_gain=1.0, tremor_gain=0.5)

    calm = policy.act(_obs(tremor_arv=0.0)).motor_command
    shaking = policy.act(_obs(tremor_arv=0.4)).motor_command
    saturated = policy.act(_obs(tremor_arv=1.0, target_output=-0.9)).motor_command

    assert calm == pytest.approx(0.4)
    assert shaking == pytest.approx(0.48)
    assert saturated == -1.0


def test_beats_the_untuned_pid_on_hard_seeds_it_was_not_searched_on():
    seeds = range(2000, 2010)

    tuned = sum(run_episode(make_policy("pid_tuned"), "hard", s).score for s in seeds)
    plain = sum(run_episode(make_policy("pid"), "hard", s).score for s in seeds)

    assert tuned > plain


def test_search_refuses_leaderboard_seeds():
    with pytest.raises(ValueError, match="leaderboard seeds"):
        pid_search.search(seeds=[9, 1000], population=2, iterations=1)


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"seeds": []}, "seeds"),
        ({"population": 0}, "population"),
        ({"population": -3}, "population"),
        ({"iterations": 0}, "iterations"),
        ({"workers": 0}, "workers"),
    ],
    ids=["no-seeds", "zero-population", "negative-population", "zero-iterations", "zero-workers"],
)
def test_search_rejects_invalid_inputs(overrides: dict, field: str) -> None:
    options = {
        "task_id": "easy",
        "seeds": [1000],
        "population": 2,
        "iterations": 1,
        **overrides,
    }

    with pytest.raises(ValueError, match=field):
        pid_search.search(**options)


def test_search_returns_settings_within_bounds():
    result = pid_search.search(task_id="easy", seeds=[1000], population=2, iterations=1)

    for name, (low, high) in pid_search.BOUNDS.items():
        assert low <= result["settings"][name] <= high
    assert result["settings"]["min_amp"] <= result["settings"]["max_amp"]


def test_search_records_one_monotonic_entry_per_iteration():
    result = pid_search.search(task_id="easy", seeds=[1000], population=2, iterations=3)

    history = result["history"]
    assert [entry["iteration"] for entry in history] == [1, 2, 3]

    best_scores = [entry["best_mean"] for entry in history]
    assert best_scores == sorted(best_scores), "best-so-far must never decrease"
    assert best_scores[-1] == pytest.approx(result["training_mean"])


def test_search_output_keeps_its_final_fields_and_a_compact_history():
    result = pid_search.search(task_id="easy", seeds=[1000], population=2, iterations=1)

    assert set(result) == {
        "task_id",
        "seeds",
        "population",
        "iterations",
        "history",
        "training_mean",
        "settings",
    }
    assert set(result["history"][0]) == {"iteration", "best_mean"}
