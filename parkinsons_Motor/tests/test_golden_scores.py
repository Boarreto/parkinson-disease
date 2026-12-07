"""Golden-score regression test.

Pins grader scores and rewards for a fixed policy on every public task and three
seeds. A failure means environment dynamics, rewards or graders changed. If the
change is intentional, regenerate with ``python -m parkinsons_Motor.tests.golden``
and document the effect on results (see CONTRIBUTING.md).
"""

import json

import pytest

from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment
from parkinsons_Motor.tests.golden import GOLDEN_PATH, reference_rollout

GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def env() -> ParkinsonsMotorEnvironment:
    return ParkinsonsMotorEnvironment()


def test_golden_covers_every_public_task() -> None:
    from parkinsons_Motor.tests.golden import SEEDS, public_tasks

    assert {(g["task_id"], g["seed"]) for g in GOLDEN} == {
        (t, s) for t in public_tasks() for s in SEEDS
    }


@pytest.mark.parametrize("expected", GOLDEN, ids=lambda g: f"{g['task_id']}-seed{g['seed']}")
def test_scores_match_golden(env: ParkinsonsMotorEnvironment, expected: dict) -> None:
    actual = reference_rollout(env, expected["task_id"], expected["seed"])
    assert actual["grader_score"] == pytest.approx(expected["grader_score"], abs=1e-6)
    assert actual["total_reward"] == pytest.approx(expected["total_reward"], abs=1e-6)
    assert actual["episode_success"] == expected["episode_success"]
