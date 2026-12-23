"""Tune the PID controller's settings by cross-entropy search on training seeds.

The settings of ``pid_tuned`` come from this script. It searches on seeds 1000 and up,
so the leaderboard seeds 0-9 play no part in choosing them::

    python -m parkinsons_Motor.evaluation.pid_search
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from parkinsons_Motor.policies import run_episode
from parkinsons_Motor.policies.pid import PIDPolicy, TunedPIDPolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = REPO_ROOT / "outputs" / "search" / "pid_search.json"
# Leaderboard seeds. Tuning on them would make the reported scores meaningless.
EVALUATION_SEEDS = range(10)

# name: (lower bound, upper bound). The search starts at PIDPolicy's own settings.
BOUNDS: dict[str, tuple[float, float]] = {
    "kp": (0.0, 5.0),
    "ki": (-0.5, 1.0),
    "kd": (-2.0, 3.0),
    "beta_setpoint": (0.0, 0.8),
    "tremor_setpoint": (0.0, 0.8),
    "base_amp": (0.0, 2.4),
    "side_gain": (0.0, 10.0),
    "side_threshold": (0.0, 0.6),
    "max_step": (0.01, 1.0),
    "min_amp": (0.0, 1.5),
    "max_amp": (0.5, 2.4),
    "integral_limit": (0.0, 6.0),
    "pulse_width": (0.06, 0.20),
    "frequency": (60.0, 185.0),
    "cmd_gain": (0.5, 3.0),
    "tremor_gain": (0.0, 3.0),
}
_LOW = np.array([low for low, _ in BOUNDS.values()])
_SPAN = np.array([high - low for low, high in BOUNDS.values()])


def to_settings(point: np.ndarray) -> dict[str, float]:
    """Map a point in the unit cube to controller settings, rounded as they are committed."""
    values = _LOW + np.clip(point, 0.0, 1.0) * _SPAN
    settings = {name: round(float(value), 4) for name, value in zip(BOUNDS, values)}
    settings["min_amp"] = min(settings["min_amp"], settings["max_amp"])
    return settings


def start_point() -> np.ndarray:
    pid = PIDPolicy()
    values = [getattr(pid, name, 0.0) for name in BOUNDS]
    return (np.array(values) - _LOW) / _SPAN


def _score(task_id: str, job: tuple[np.ndarray, int]) -> float:
    point, seed = job
    return run_episode(TunedPIDPolicy(**to_settings(point)), task_id, seed).score


def search(
    *,
    task_id: str = "hard",
    seeds: Sequence[int] = range(1000, 1032),
    population: int = 64,
    iterations: int = 30,
    workers: int = 1,
) -> dict:
    """Return the best settings found, with their mean score on ``seeds``.

    ``history`` holds one ``{"iteration", "best_mean"}`` entry per completed
    iteration, so a finished run shows how the best-so-far score developed
    without re-running it.
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("seeds must not be empty")
    if population < 1:
        raise ValueError(f"population must be >= 1, got {population}")
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if set(seeds) & set(EVALUATION_SEEDS):
        raise ValueError("training seeds must not include the leaderboard seeds 0-9")
    rng = np.random.default_rng(0)
    mean, std = start_point(), np.full(len(BOUNDS), 0.2)
    best_score, best_point = float("-inf"), mean
    score = partial(_score, task_id)
    pool = Pool(workers) if workers > 1 else None
    history: list[dict[str, float]] = []
    try:
        for iteration in range(1, iterations + 1):
            points = np.clip(mean + std * rng.standard_normal((population, len(BOUNDS))), 0, 1)
            points[0] = mean
            jobs = [(point, seed) for point in points for seed in seeds]
            scores = pool.map(score, jobs, len(seeds)) if pool else list(map(score, jobs))
            means = np.array(scores).reshape(population, len(seeds)).mean(axis=1)
            order = np.argsort(means)[::-1]
            elite = points[order[: max(2, population // 6)]]
            # The added floor keeps the search from collapsing onto one point early.
            mean, std = elite.mean(axis=0), elite.std(axis=0) + 0.02
            if means[order[0]] > best_score:
                best_score, best_point = float(means[order[0]]), points[order[0]].copy()
            history.append({"iteration": iteration, "best_mean": round(best_score, 4)})
            print(f"iteration {iteration}/{iterations} best {best_score:.3f}", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    return {
        "task_id": task_id,
        "seeds": seeds,
        "population": population,
        "iterations": iterations,
        "history": history,
        "training_mean": round(best_score, 4),
        "settings": to_settings(best_point),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--task", default="hard")
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--num-seeds", type=int, default=32)
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=JSON_PATH)
    args = parser.parse_args(argv)
    result = search(
        task_id=args.task,
        seeds=range(args.first_seed, args.first_seed + args.num_seeds),
        population=args.population,
        iterations=args.iterations,
        workers=args.workers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
