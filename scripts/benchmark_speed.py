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
import platform
import time
from collections.abc import Callable

import gymnasium as gym
import numpy as np

import parkinsons_Motor.gym_env  # noqa: F401  (registers MotorAssist/<task>-v0)
from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

TASKS = ("easy", "medium", "hard")


def _time_episodes(run_episode: Callable[[int], int], episodes: int) -> tuple[float, float]:
    """Run ``episodes`` episodes and return (steps per second, episodes per second)."""
    steps = 0
    start = time.perf_counter()
    for seed in range(episodes):
        steps += run_episode(seed)
    elapsed = time.perf_counter() - start
    return steps / elapsed, episodes / elapsed


def _environment_runner(task_id: str) -> Callable[[int], int]:
    env = ParkinsonsMotorEnvironment()
    # The unscaled Gymnasium action space holds the physical bounds of each parameter.
    space = gym.make(f"MotorAssist/{task_id}-v0").action_space
    space.seed(0)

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

    return run


def _gym_runner(task_id: str) -> Callable[[int], int]:
    env = gym.make(f"MotorAssist/{task_id}-v0", rescale_actions=True)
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

    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=10, help="episodes per task and interface")
    args = parser.parse_args(argv)

    # Load the calibration once so it is not counted in the first measurement.
    ParkinsonsMotorEnvironment().reset(task_id="easy", seed=0)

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
            steps_per_s, episodes_per_s = _time_episodes(runner(task_id), args.episodes)
            print(f"| {task_id} | {name} | {steps_per_s:,.0f} | {episodes_per_s:,.1f} |")


if __name__ == "__main__":
    main()
