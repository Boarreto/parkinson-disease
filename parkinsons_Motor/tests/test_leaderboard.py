"""The leaderboard is generated from committed results, and those results reproduce."""

import json

import pytest

from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.evaluation import leaderboard
from parkinsons_Motor.evaluation.evaluate import evaluate
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

ROOT = leaderboard.REPO_ROOT


def _rounded(value, digits=9):
    """Round floats so results compare across numpy/Python builds (they differ in the last bit)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v, digits) for v in value]
    return value


def test_committed_leaderboard_matches_a_fresh_build():
    markdown, entries = leaderboard.build()
    assert (ROOT / leaderboard.MD_PATH).read_text(encoding="utf-8") == markdown, (
        "docs/LEADERBOARD.md is stale: run python -m parkinsons_Motor.evaluation.leaderboard"
    )
    assert _rounded(
        json.loads((ROOT / leaderboard.JSON_PATH).read_text(encoding="utf-8"))
    ) == _rounded(entries)


def test_every_row_cites_an_existing_result_file_and_no_placeholder():
    for entry in leaderboard.collect():
        assert (ROOT / entry["source"]).exists()
        assert entry["source"] != "outputs/benchmark/summary.json"  # holds placeholders (#60)


def test_committed_baselines_reproduce():
    committed = json.loads((ROOT / leaderboard.BASELINES).read_text(encoding="utf-8"))
    cfg = committed["config"]
    fresh = evaluate(cfg["policies"], cfg["tasks"], cfg["seeds"])
    key = lambda e: (e["policy"], e["task_id"], e["seed"])  # noqa: E731
    assert {key(e): round(e["score"], 9) for e in fresh["episodes"]} == {
        key(e): round(e["score"], 9) for e in committed["episodes"]
    }


def _replay(rollout):
    env = ParkinsonsMotorEnvironment()
    obs = env.reset(task_id=rollout["task_id"], seed=rollout["seed"])
    rewards = []
    for amp in rollout["amplitudes"]:
        obs = env.step(
            ParkinsonsMotorAction(
                motor_command=max(-1.0, min(1.0, obs.target_output)),
                dbs_amplitude=amp,
                dbs_pulse_width=0.13,
                dbs_frequency=130.0,
            )
        )
        rewards.append(obs.reward)
    return rewards, obs.grader_score


@pytest.mark.parametrize("model", sorted(leaderboard.LLM_RUNS))
def test_saved_llm_rollouts_replay_in_the_current_environment(model):
    """Backs the leaderboard note: same dynamics and grader as when the runs were made."""
    run = json.loads((ROOT / leaderboard.LLM_RUNS[model]).read_text(encoding="utf-8"))
    for task in run["per_task"]:
        for rollout in task["rollouts"]:
            rewards, score = _replay(rollout)
            assert rewards == pytest.approx(rollout["rewards"], abs=1e-3)
            if model.startswith("Qwen2.5-7B") and rollout["task_id"] == "easy":
                # Held exactly 1.2 mA, the cut-off of easy's 0.14 penalty rule (#229): whether
                # the mean lands above or below it depends on the numpy/Python build.
                gap = score - rollout["score"]
                assert gap == pytest.approx(0.0, abs=1e-4) or gap == pytest.approx(0.14, abs=1e-4)
            else:
                assert score == pytest.approx(rollout["score"], abs=1e-4)
