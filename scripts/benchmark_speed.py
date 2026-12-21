"""Measure environment throughput: steps per second and episodes per second.

Times episodes of uniformly random actions on easy, medium and hard, both with
``ParkinsonsMotorEnvironment`` directly and with the Gymnasium wrapper. The one-time
calibration load is done before timing starts.

Usage (from the repository root):
    uv run --project parkinsons_Motor --extra rl python scripts/benchmark_speed.py
    uv run --project parkinsons_Motor --extra rl python scripts/benchmark_speed.py --episodes 20
"""

from __future__ import annotations

import argparse
import math
import platform
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import gymnasium as gym
import numpy as np

import parkinsons_Motor.gym_env  # noqa: F401  (registers MotorAssist/<task>-v0)
from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

TASKS = ("easy", "medium", "hard")


def _positive_int(raw: str) -> int:
    """Parse a positive integer CLI argument for argparse."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _time_episodes(run_episode: Callable[[int], int], episodes: int) -> tuple[float, float]:
    """Run ``episodes`` episodes and return (steps per second, episodes per second)."""
    if episodes < 1:
        raise ValueError("episodes must be a positive integer")
    steps = 0
    start = time.perf_counter()
    for seed in range(episodes):
        steps += run_episode(seed)
    elapsed = time.perf_counter() - start
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError("elapsed wall time must be positive and finite")
    steps_per_s = steps / elapsed
    episodes_per_s = episodes / elapsed
    if not (math.isfinite(steps_per_s) and math.isfinite(episodes_per_s)):
        raise ValueError("benchmark throughput rates must be finite")
    return steps_per_s, episodes_per_s


def _close_env(env: Any) -> None:
    """Close ``env`` when it owns a ``close`` method."""
    close = getattr(env, "close", None)
    if callable(close):
        close()


@contextmanager
def _action_space(task_id: str) -> Iterator[gym.spaces.Space]:
    """Yield the task's action space, closing the temporary env that owns it."""
    env = gym.make(f"MotorAssist/{task_id}-v0")
    try:
        # The unscaled Gymnasium action space holds the physical bounds of each parameter.
        space = env.action_space
        space.seed(0)
        yield space
    finally:
        _close_env(env)


@contextmanager
def _environment_runner(task_id: str) -> Iterator[Callable[[int], int]]:
    """Yield a run function that steps a direct environment across episodes.

    The direct environment is closed when the runner's context exits, even if an
    episode or the timing raises. The temporary env used only to read the action
    space is closed as soon as the space is obtained.
    """
    env = ParkinsonsMotorEnvironment()
    try:
        with _action_space(task_id) as space:

            def run(seed: int) -> int:
                obs = env.reset(task_id=task_id, seed=seed)
                steps = 0
                while not obs.done:
                    motor, amplitude, pulse_width, frequency = (float(x) for x in space.sample())
                    obs = env.step(
                        ParkinsonsMotorAction(
                            motor_command=motor,
                            dbs_amplitude=amplitude,
                            dbs_pulse_width=pulse_width,
                            dbs_frequency=frequency,
                        )
                    )
                    steps += 1
                return steps

        yield run
    finally:
        _close_env(env)


@contextmanager
def _gym_runner(task_id: str) -> Iterator[Callable[[int], int]]:
    """Yield a run function that steps a Gymnasium-wrapped environment."""
    env = gym.make(f"MotorAssist/{task_id}-v0", rescale_actions=True)
    try:
        env.action_space.seed(0)

        def run(seed: int) -> int:
            env.reset(seed=seed)
            steps = 0
            done = False
            while not done:
                _, _, terminated, truncated, _ = env.step(env.action_space.sample())
                done = terminated or truncated
                steps += 1
            return steps

        yield run
    finally:
        _close_env(env)


def _load_calibration() -> None:
    """Reset one environment to load the calibration, closing it afterwards."""
    env = ParkinsonsMotorEnvironment()
    try:
        env.reset(task_id="easy", seed=0)
    finally:
        _close_env(env)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--episodes", type=_positive_int, default=10, help="episodes per task and interface"
    )
    args = parser.parse_args(argv)

    # Load the calibration once so it is not counted in the first measurement.
    _load_calibration()

    print(f"Machine: {platform.processor() or platform.machine()} | {platform.system()} "
          f"{platform.release()} | Python {platform.python_version()} | numpy {np.__version__}")  # fmt: skip
    print(f"Random actions, {args.episodes} episodes per task and interface\n")
    print("| Task | Interface | Steps/s | Episodes/s |")
    print("|---|---|---:|---:|")
    for task_id in TASKS:
        for name, runner in (
            ("ParkinsonsMotorEnvironment", _environment_runner),
            ("Gymnasium wrapper", _gym_runner),
        ):
            # Setup (environment creation, action space acquisition) happens here,
            # before the timed region; cleanup happens when the context exits.
            with runner(task_id) as run:
                steps_per_s, episodes_per_s = _time_episodes(run, args.episodes)
            print(f"| {task_id} | {name} | {steps_per_s:,.0f} | {episodes_per_s:,.1f} |")


if __name__ == "__main__":
    main()
