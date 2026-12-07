"""Smoke test for the rollout-collection CLI (training/rollout_collection.py)."""

import sys

from parkinsons_Motor.training import rollout_collection
from parkinsons_Motor.training.trajectory import DBSTrajectoryDataset

EASY_EPISODE_STEPS = 36


def test_cli_writes_an_easy_episode_that_loads_back(server_url, tmp_path, monkeypatch, capsys):
    out = tmp_path / "traj"
    monkeypatch.setattr(
        sys,
        "argv",
        ["rollout_collection", "--env-url", server_url, "--episodes", "1",
         "--policy", "heuristic", "--tasks", "easy", "--seeds", "0", "--output-dir", str(out)],
    )  # fmt: skip
    rollout_collection.main()

    dataset = DBSTrajectoryDataset.load_dir(out)
    assert len(dataset) == 1
    trajectory = dataset[0]
    assert (trajectory.task_id, trajectory.seed, trajectory.policy) == ("easy", 0, "heuristic")
    assert trajectory.env_error is None
    assert len(trajectory) == EASY_EPISODE_STEPS
    assert trajectory.steps[-1].done
    assert "Dataset summary" in capsys.readouterr().out


def test_collect_trajectories_with_the_constant_policy(server_url, tmp_path):
    dataset = rollout_collection.collect_trajectories(
        server_url, episodes=1, policy="constant", tasks=["easy"], seeds=[0], output_dir=tmp_path
    )
    assert len(dataset) == 1
    assert len(DBSTrajectoryDataset.load_dir(tmp_path)) == 1
    amplitudes = set(dataset[0].amplitudes())
    assert len(amplitudes) == 1  # the constant policy never changes its amplitude
    assert len(dataset[0]) == EASY_EPISODE_STEPS
