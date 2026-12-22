"""Smoke test for the rollout-collection CLI (training/rollout_collection.py)."""

import sys

import pytest

from parkinsons_Motor.tasks.registry import TASK_REGISTRY
from parkinsons_Motor.training import rollout_collection
from parkinsons_Motor.training.trajectory import DBSTrajectory, DBSTrajectoryDataset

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


def _collect_hard(server_url, tmp_path, monkeypatch, *extra):
    argv = ["rollout_collection", "--env-url", server_url, "--episodes", "1", "--policy", "constant",
            "--tasks", "hard", "--seeds", "0", "--output-dir", str(tmp_path), *extra]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    rollout_collection.main()
    return DBSTrajectoryDataset.load_dir(tmp_path)[0]


def _parse(monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["rollout_collection", "--env-url", "http://unused", *extra])
    return rollout_collection._parse_args()


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_default_step_caps_are_the_registry_episode_lengths(task_id, monkeypatch):
    caps = rollout_collection._step_caps(_parse(monkeypatch))
    assert caps[task_id] == TASK_REGISTRY[task_id].n_steps


def test_an_explicit_step_cap_overrides_only_its_own_task(monkeypatch):
    caps = rollout_collection._step_caps(_parse(monkeypatch, "--max-steps-hard", "20"))
    assert caps["hard"] == 20
    assert caps["easy"] == TASK_REGISTRY["easy"].n_steps


def test_the_default_hard_collection_runs_to_the_terminal_grader(server_url, tmp_path, monkeypatch):
    trajectory = _collect_hard(server_url, tmp_path, monkeypatch)
    assert len(trajectory) == TASK_REGISTRY["hard"].n_steps
    assert trajectory.steps[-1].done and trajectory.env_error is None


def test_an_explicit_short_cap_stops_the_episode_early(server_url, tmp_path, monkeypatch):
    trajectory = _collect_hard(server_url, tmp_path, monkeypatch, "--max-steps-hard", "20")
    assert len(trajectory) == 20
    assert not trajectory.steps[-1].done


def _stub_no_connect(monkeypatch):
    """Fail if any episode rollout tries to contact a server."""
    calls = []

    def _fake_run(**kwargs):
        calls.append(kwargs)
        raise AssertionError("server connection should not be attempted")

    monkeypatch.setattr(rollout_collection, "_run_one_episode_sync", _fake_run)
    return calls


@pytest.mark.parametrize("tasks", [[], ()])
def test_collect_trajectories_rejects_empty_tasks(tasks, monkeypatch):
    calls = _stub_no_connect(monkeypatch)
    with pytest.raises(ValueError, match="tasks"):
        rollout_collection.collect_trajectories("http://unused", tasks=tasks)
    assert calls == []


@pytest.mark.parametrize("episodes", [-1, -10])
def test_collect_trajectories_rejects_negative_episodes(episodes, monkeypatch):
    calls = _stub_no_connect(monkeypatch)
    with pytest.raises(ValueError, match="episodes"):
        rollout_collection.collect_trajectories("http://unused", episodes=episodes)
    assert calls == []


def test_collect_trajectories_rejects_unknown_policy(monkeypatch):
    calls = _stub_no_connect(monkeypatch)
    with pytest.raises(ValueError, match="bogus") as exc_info:
        rollout_collection.collect_trajectories("http://unused", policy="bogus")
    message = str(exc_info.value)
    for supported in rollout_collection.SUPPORTED_POLICIES:
        assert supported in message
    assert calls == []


@pytest.mark.parametrize("bad_cap", [0, -1, -50])
def test_collect_trajectories_rejects_non_positive_step_caps(bad_cap, monkeypatch):
    calls = _stub_no_connect(monkeypatch)
    with pytest.raises(ValueError, match="hard"):
        rollout_collection.collect_trajectories(
            "http://unused",
            tasks=["hard"],
            max_steps_per_task={"hard": bad_cap},
        )
    assert calls == []


def test_collect_trajectories_zero_episodes_returns_empty_dataset(tmp_path, monkeypatch):
    calls = _stub_no_connect(monkeypatch)
    out = tmp_path / "empty_traj"
    dataset = rollout_collection.collect_trajectories(
        "http://unused",
        episodes=0,
        output_dir=out,
    )
    assert len(dataset) == 0
    assert calls == []
    assert not out.exists()


def test_collect_trajectories_empty_seeds_uses_deterministic_random_seeds(monkeypatch):
    recorded_seeds = []

    def _fake_run(**kwargs):
        recorded_seeds.append(kwargs["seed"])
        return DBSTrajectory(
            episode_id=kwargs["episode_id"],
            task_id=kwargs["task_id"],
            seed=kwargs["seed"],
            policy=kwargs["policy"],
        )

    monkeypatch.setattr(rollout_collection, "_run_one_episode_sync", _fake_run)

    first = rollout_collection.collect_trajectories(
        "http://unused", episodes=3, tasks=["easy"], seeds=[]
    )
    first_seeds = list(recorded_seeds)
    recorded_seeds.clear()

    second = rollout_collection.collect_trajectories(
        "http://unused", episodes=3, tasks=["easy"], seeds=[]
    )
    assert len(first) == 3
    assert len(second) == 3
    assert all(isinstance(s, int) for s in first_seeds)
    assert first_seeds == recorded_seeds


@pytest.mark.parametrize(
    ("extra_args", "expected_text"),
    [
        (["--episodes", "-1"], "episodes"),
        (["--max-steps-hard", "0"], "hard"),
        (["--max-steps-easy", "-3"], "easy"),
        (["--policy", "bogus"], "bogus"),
    ],
)
def test_cli_surfaces_validation_errors_cleanly(extra_args, expected_text, monkeypatch, capsys):
    calls = _stub_no_connect(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["rollout_collection", "--env-url", "http://unused", *extra_args]
    )
    with pytest.raises(SystemExit) as exc_info:
        rollout_collection.main()

    assert exc_info.value.code != 0
    err = capsys.readouterr().err
    assert expected_text in err
    assert "Traceback" not in err
    assert calls == []


def test_cli_zero_episodes_exits_cleanly_without_connecting(tmp_path, monkeypatch, capsys):
    calls = _stub_no_connect(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rollout_collection",
            "--env-url",
            "http://unused",
            "--episodes",
            "0",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    rollout_collection.main()
    assert "Dataset summary" in capsys.readouterr().out
    assert calls == []
