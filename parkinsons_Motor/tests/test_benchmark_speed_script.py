"""Tests for the resource cleanup in scripts/benchmark_speed.py.

The benchmark's environments are faked, so no full episode or calibration data is needed.
"""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "benchmark_speed.py"


def load_script():
    spec = importlib.util.spec_from_file_location("benchmark_speed", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeObs:
    def __init__(self, done: bool) -> None:
        self.done = done


class FakeActionSpace:
    def __init__(self) -> None:
        self.seed_calls: list[int] = []

    def seed(self, seed: int) -> None:
        self.seed_calls.append(seed)

    def sample(self) -> tuple[float, float, float, float]:
        return (0.1, 0.5, 0.12, 130.0)


DIRECT_ENVS: list[FakeDirectEnv] = []
GYM_ENVS: list[FakeGymEnv] = []


class FakeDirectEnv:
    def __init__(
        self, *, fail_reset: bool = False, done: bool = True, fail_step: bool = False
    ) -> None:
        self.fail_reset = fail_reset
        self.done = done
        self.fail_step = fail_step
        self.closed = False
        self.reset_count = 0
        self.step_count = 0
        DIRECT_ENVS.append(self)

    def reset(self, task_id=None, seed=None, **kwargs: Any) -> FakeObs:
        if self.fail_reset:
            raise RuntimeError("reset failed")
        self.reset_count += 1
        return FakeObs(done=self.done)

    def step(self, action: Any) -> Any:
        if self.fail_step:
            raise RuntimeError("step failed")
        raise AssertionError("step must not be called for a finished episode")

    def close(self) -> None:
        self.closed = True


class FakeGymEnv:
    def __init__(self, *, fail_reset: bool = False, fail_step: bool = False) -> None:
        self.fail_reset = fail_reset
        self.fail_step = fail_step
        self.action_space = FakeActionSpace()
        self.closed = False
        self.reset_count = 0
        self.step_count = 0
        GYM_ENVS.append(self)

    def reset(self, seed=None, **kwargs: Any) -> FakeObs:
        if self.fail_reset:
            raise RuntimeError("reset failed")
        self.reset_count += 1
        return FakeObs(done=True)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if self.fail_step:
            raise RuntimeError("step failed")
        self.step_count += 1
        return (FakeObs(done=True), 0.0, True, False, {})

    def close(self) -> None:
        self.closed = True


def fake_gym_make(spec: str, **kwargs: Any) -> FakeGymEnv:
    return FakeGymEnv()


@pytest.fixture(autouse=True)
def _reset_fake_instances() -> None:
    DIRECT_ENVS.clear()
    GYM_ENVS.clear()


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    module = load_script()
    monkeypatch.setattr(module, "gym", SimpleNamespace(make=fake_gym_make))
    monkeypatch.setattr(module, "ParkinsonsMotorEnvironment", FakeDirectEnv)
    return SimpleNamespace(module=module)


def direct_envs() -> list[FakeDirectEnv]:
    return DIRECT_ENVS


def gym_envs() -> list[FakeGymEnv]:
    return GYM_ENVS


def patch_direct_env(monkeypatch: pytest.MonkeyPatch, module: Any, **kwargs: Any) -> None:
    monkeypatch.setattr(module, "ParkinsonsMotorEnvironment", lambda: FakeDirectEnv(**kwargs))


def test_action_space_context_closes_temporary_env(benchmark) -> None:
    module = benchmark.module
    with module._action_space("easy") as space:
        assert isinstance(space, FakeActionSpace)
        assert space.seed_calls == [0]
        assert len(gym_envs()) == 1
        assert not gym_envs()[0].closed
    assert gym_envs()[0].closed


def test_environment_runner_closes_envs_after_success(benchmark) -> None:
    module = benchmark.module
    with module._environment_runner("easy") as run:
        assert run(0) == 0
        # Setup happened before the episode; cleanup has not run yet.
        assert not direct_envs()[-1].closed
        # The temporary env only provided the action space, so it is already closed.
        assert gym_envs()[0].closed
    assert direct_envs()[-1].closed
    assert gym_envs()[0].closed


def test_environment_runner_closes_envs_when_reset_raises(benchmark, monkeypatch) -> None:
    patch_direct_env(monkeypatch, benchmark.module, fail_reset=True)
    module = benchmark.module
    with pytest.raises(RuntimeError), module._environment_runner("easy") as run:
        run(0)
    assert direct_envs()[-1].closed
    assert gym_envs()[0].closed


def test_environment_runner_closes_envs_when_step_raises(benchmark, monkeypatch) -> None:
    patch_direct_env(monkeypatch, benchmark.module, done=False, fail_step=True)
    module = benchmark.module
    with pytest.raises(RuntimeError), module._environment_runner("easy") as run:
        run(0)
    assert direct_envs()[-1].closed
    assert gym_envs()[0].closed


def test_runner_closes_envs_when_timing_raises(benchmark, monkeypatch) -> None:
    patch_direct_env(monkeypatch, benchmark.module, fail_reset=True)
    module = benchmark.module
    with pytest.raises(RuntimeError), module._environment_runner("easy") as run:
        module._time_episodes(run, 1)
    assert direct_envs()[-1].closed
    assert gym_envs()[0].closed


def test_gym_runner_closes_env_after_success(benchmark) -> None:
    module = benchmark.module
    with module._gym_runner("easy") as run:
        assert run(0) == 1
        assert not gym_envs()[0].closed
        assert gym_envs()[0].action_space.seed_calls == [0]
    assert gym_envs()[0].closed


def test_gym_runner_closes_env_when_step_raises(benchmark) -> None:
    module = benchmark.module
    with module._gym_runner("easy") as run:
        gym_envs()[-1].fail_step = True
        with pytest.raises(RuntimeError):
            run(0)
    assert gym_envs()[-1].closed


def test_load_calibration_closes_env(benchmark, monkeypatch) -> None:
    patch_direct_env(monkeypatch, benchmark.module)
    benchmark.module._load_calibration()
    env = direct_envs()[-1]
    assert env.reset_count == 1
    assert env.closed


@pytest.mark.parametrize("bad_episodes", ["0", "-1", "-5"])
def test_main_rejects_non_positive_episodes_before_setup(
    benchmark, monkeypatch, capsys, bad_episodes: str
) -> None:
    module = benchmark.module
    called = False

    def fail_if_called() -> None:
        nonlocal called
        called = True
        raise AssertionError("_load_calibration must not run for invalid --episodes")

    monkeypatch.setattr(module, "_load_calibration", fail_if_called)
    with pytest.raises(SystemExit) as exc_info:
        module.main(["--episodes", bad_episodes])
    assert exc_info.value.code == 2
    assert not called
    assert direct_envs() == []
    assert gym_envs() == []
    err = capsys.readouterr().err
    assert "--episodes" in err
    assert "positive" in err


def test_time_episodes_returns_finite_rates_and_guards_elapsed(benchmark, monkeypatch) -> None:
    module = benchmark.module
    ticks = iter([10.0, 10.5])
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(ticks))
    steps_per_s, episodes_per_s = module._time_episodes(lambda seed: 4, 2)
    assert math.isfinite(steps_per_s)
    assert math.isfinite(episodes_per_s)
    assert steps_per_s == pytest.approx(16.0)
    assert episodes_per_s == pytest.approx(4.0)

    zero_ticks = iter([5.0, 5.0])
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(zero_ticks))
    with pytest.raises(ValueError, match="elapsed"):
        module._time_episodes(lambda seed: 4, 1)


def test_main_short_run_reports_finite_rates(benchmark, monkeypatch, capsys) -> None:
    module = benchmark.module
    clock = iter(float(i) * 0.25 for i in range(1, 30))
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(clock))
    module.main(["--episodes", "2"])
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if re.match(r"^\|\s*(easy|medium|hard)\s*\|", line)]
    assert len(rows) == len(module.TASKS) * 2
    for row in rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        steps_rate = float(cells[2].replace(",", ""))
        episodes_rate = float(cells[3].replace(",", ""))
        assert math.isfinite(steps_rate) and steps_rate >= 0.0
        assert math.isfinite(episodes_rate) and episodes_rate > 0.0
    assert all(env.closed for env in direct_envs())
    assert all(env.closed for env in gym_envs())
