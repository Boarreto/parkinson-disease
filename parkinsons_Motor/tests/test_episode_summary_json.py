"""Episode summaries remain JSON-safe without serialising trajectories."""

import json

import pytest

from parkinsons_Motor.policies.rollout import EpisodeResult
from parkinsons_Motor.training.trajectory import DBSTrajectory


@pytest.mark.parametrize("recorded", [False, True])
def test_episode_summary_serializes_without_trajectory(recorded: bool) -> None:
    details = {"motor_score": 0.75, "safe": True} if recorded else {}
    result = EpisodeResult(
        policy="synthetic",
        task_id="sample",
        seed=7 if recorded else None,
        patient_profile_id="sample-profile",
        score=0.75,
        success=True,
        n_steps=3,
        total_reward=1.5,
        privileged=False,
        score_details=details,
        trajectory=DBSTrajectory(episode_id="sample-episode", task_id="sample")
        if recorded
        else None,
    )
    summary = json.loads(json.dumps(result.to_dict()))
    assert summary == {
        "policy": "synthetic",
        "task_id": "sample",
        "seed": 7 if recorded else None,
        "patient_profile_id": "sample-profile",
        "score": 0.75,
        "success": True,
        "n_steps": 3,
        "total_reward": 1.5,
        "privileged": False,
        "score_details": details,
    }
    assert "trajectory" not in summary


def _assert_equal_with_types(actual: object, expected: object) -> None:
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal_with_types(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_equal_with_types(actual_item, expected_item)
    else:
        assert actual == expected


def test_episode_summary_json_round_trip_preserves_nested_types_and_unicode() -> None:
    details = {
        "note": "café α-β 試験",
        "counts": [0, 1, 42],
        "flags": {"active": True, "triggered": False, "missing": None},
        "nested": {
            "ratio": 0.75,
            "offset": -1.5,
            "items": [{"label": "μV", "ok": True, "value": 1}, None, []],
        },
    }
    result = EpisodeResult(
        policy="synthetic-café",
        task_id="sample-β",
        seed=0,
        patient_profile_id="profile-試験",
        score=0.5,
        success=False,
        n_steps=1,
        total_reward=0.0,
        privileged=True,
        score_details=details,
    )

    expected = {
        "policy": "synthetic-café",
        "task_id": "sample-β",
        "seed": 0,
        "patient_profile_id": "profile-試験",
        "score": 0.5,
        "success": False,
        "n_steps": 1,
        "total_reward": 0.0,
        "privileged": True,
        "score_details": details,
    }

    summary = json.loads(json.dumps(result.to_dict()))
    _assert_equal_with_types(summary, expected)
    assert "trajectory" not in summary
