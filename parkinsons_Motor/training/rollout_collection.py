"""Collect trajectories with direct OpenEnv environment access.

Mirrors the bio-experiment winner's ``training/rollout_collection.py`` -
runs episodes against the live HF Space (or a local env), persists each
trajectory as JSON, and prints summary metrics. Lets reviewers reproduce
the policy's behaviour offline without re-running GRPO.

Two policies are built in (no LLM required):

  * ``constant``   - emits the clinical default (1.5 mA, 0.13 ms, 130 Hz)
                     every step. Acts as the "always-on cDBS" baseline used
                     by the clinical benchmark.
  * ``heuristic``  - uses the rule-based policy from
                     :func:`parkinsons_Motor.train.heuristic_action`, which
                     is roughly the strategy a clinician trained on the
                     literature would deploy.

Usage::

    python -m parkinsons_Motor.training.rollout_collection \
        --env-url https://virustechhacks-parkinsons-motor.hf.space \
        --episodes 24 --policy heuristic \
        --output-dir artifacts/baseline_traj
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..tasks.registry import TASK_REGISTRY
from .evaluation import EvaluationSuite
from .trajectory import DBSTrajectory, DBSTrajectoryDataset

logger = logging.getLogger(__name__)


# ─── Policies ────────────────────────────────────────────────────────────

SUPPORTED_POLICIES = ("constant", "heuristic")


def _clinical_default_action() -> dict[str, float]:
    """Always-on continuous-DBS clinical default - ~midpoint of the safe window."""
    return {
        "dbs_amplitude": 1.5,
        "dbs_pulse_width": 0.13,
        "dbs_frequency": 130.0,
        "motor_command": 0.0,
    }


def _heuristic_action(
    obs: dict[str, Any], task_id: str, last_amp: float | None
) -> dict[str, float]:
    """Lazy-import the heuristic from parkinsons_Motor.train so we share its rules."""
    from parkinsons_Motor.train import heuristic_action as _heur

    a = _heur(obs, task_id=task_id, last_amp=last_amp)
    return {
        "dbs_amplitude": float(a.dbs_amplitude),
        "dbs_pulse_width": float(a.dbs_pulse_width),
        "dbs_frequency": float(a.dbs_frequency),
        "motor_command": float(getattr(a, "motor_command", 0.0)),
    }


# ─── Single-episode driver ───────────────────────────────────────────────


async def _run_one_episode(
    env_url: str,
    task_id: str,
    seed: int | None,
    *,
    policy: str,
    max_steps: int | None,
    episode_id: str,
) -> DBSTrajectory:
    from parkinsons_Motor.core.models import ParkinsonsMotorAction
    from parkinsons_Motor.train import ParkinsonsMotorEnv, _obs_to_dict

    traj = DBSTrajectory(
        episode_id=episode_id,
        task_id=task_id,
        seed=seed,
        policy=policy,
        metadata={"env_url": env_url},
    )

    env = ParkinsonsMotorEnv(base_url=env_url)
    await env.__aenter__()
    last_amp: float | None = None
    try:
        reset_kwargs: dict[str, Any] = {"task_id": task_id}
        if seed is not None:
            reset_kwargs["seed"] = seed
        result = await env.reset(**reset_kwargs)
        obs = result.observation

        step = 0
        while True:
            if max_steps is not None and step >= max_steps:
                break
            obs_dict = _obs_to_dict(obs)

            if policy == "constant":
                action_dict = _clinical_default_action()
            elif policy == "heuristic":
                action_dict = _heuristic_action(obs_dict, task_id=task_id, last_amp=last_amp)
            else:
                raise ValueError(
                    f"Unknown policy: {policy!r}. "
                    f"Supported policies: {', '.join(SUPPORTED_POLICIES)}."
                )
            last_amp = action_dict["dbs_amplitude"]

            action = ParkinsonsMotorAction(
                dbs_amplitude=action_dict["dbs_amplitude"],
                dbs_pulse_width=action_dict["dbs_pulse_width"],
                dbs_frequency=action_dict["dbs_frequency"],
                motor_command=action_dict["motor_command"],
            )
            try:
                result = await env.step(action)
            except Exception as exc:
                traj.env_error = str(exc)
                logger.warning("env.step raised: %s", exc)
                break
            obs = result.observation
            step += 1
            traj.add_step(
                action=action_dict,
                observation=_obs_to_dict(obs),
                reward=float(result.reward or 0.0),
                done=bool(result.done),
                parsed=True,
            )
            if result.done:
                break
    finally:
        await env.__aexit__(None, None, None)
    return traj


def _run_one_episode_sync(*args: Any, **kwargs: Any) -> DBSTrajectory:
    return asyncio.run(_run_one_episode(*args, **kwargs))


# ─── Public surface (importable from the notebook) ───────────────────────


def collect_trajectories(
    env_url: str,
    *,
    episodes: int = 12,
    policy: str = "heuristic",
    tasks: Sequence[str] = ("easy", "medium", "hard"),
    seeds: Sequence[int] | None = None,
    max_steps_per_task: dict[str, int] | None = None,
    output_dir: Path | None = None,
) -> DBSTrajectoryDataset:
    """Run heuristic/constant rollouts and persist them to disk.

    Validates all arguments before contacting any environment server.

    Args:
        env_url: Base URL of the OpenEnv server.
        episodes: Number of episodes to collect. Must be ``>= 0``; ``0`` is a
            valid empty collection that returns an empty dataset without
            contacting the server.
        policy: Policy name. Must be one of :data:`SUPPORTED_POLICIES`
            (``"constant"`` or ``"heuristic"``).
        tasks: Non-empty sequence of task IDs to cycle through.
        seeds: Optional sequence of explicit integer seeds to cycle through.
            When ``None``, defaults to ``range(episodes)``. Passing an empty
            sequence (``[]`` / ``()``) is supported and falls back to
            deterministic random seeds drawn from ``random.Random(0xDB5)``.
        max_steps_per_task: Optional mapping from task ID to an explicit step
            cap. Any non-``None`` cap must be strictly positive (``> 0``).
        output_dir: Optional directory in which to save episode JSON files.

    Raises:
        ValueError: If ``episodes < 0``, ``tasks`` is empty, ``policy`` is not
            in :data:`SUPPORTED_POLICIES`, or any non-``None`` entry in
            ``max_steps_per_task`` is ``<= 0``.

    Returns:
        A :class:`DBSTrajectoryDataset` ready to feed into
        :class:`parkinsons_Motor.training.evaluation.EvaluationSuite`.
    """
    if episodes < 0:
        raise ValueError(f"episodes must be non-negative, got {episodes}.")
    tasks = list(tasks)
    if not tasks:
        raise ValueError("tasks must be non-empty.")
    if policy not in SUPPORTED_POLICIES:
        raise ValueError(
            f"Unknown policy: {policy!r}. Supported policies: {', '.join(SUPPORTED_POLICIES)}."
        )
    max_steps_per_task = dict(max_steps_per_task) if max_steps_per_task is not None else {}
    for task_id, cap in max_steps_per_task.items():
        if cap is not None and cap <= 0:
            raise ValueError(
                f"max_steps for task {task_id!r} must be positive when provided, got {cap}."
            )

    seeds = list(seeds) if seeds is not None else list(range(episodes))
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None and episodes > 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    dataset = DBSTrajectoryDataset()
    rng = random.Random(0xDB5)
    for ep in range(episodes):
        task_id = tasks[ep % len(tasks)]
        seed = seeds[ep % len(seeds)] if seeds else rng.randrange(10**6)
        ep_id = f"{policy}-{task_id}-{seed}-{uuid.uuid4().hex[:6]}"
        max_steps = max_steps_per_task.get(task_id)
        logger.info(
            "Episode %d/%d | task=%s seed=%s policy=%s", ep + 1, episodes, task_id, seed, policy
        )
        traj = _run_one_episode_sync(
            env_url=env_url,
            task_id=task_id,
            seed=seed,
            policy=policy,
            max_steps=max_steps,
            episode_id=ep_id,
        )
        dataset.add(traj)
        if out_dir is not None:
            traj.save(out_dir / f"{traj.episode_id}.json")

    return dataset


# ─── CLI ─────────────────────────────────────────────────────────────────


# Tasks with a per-task step cap on the command line.
CAPPED_TASKS = ("easy", "medium", "hard")


def _step_caps(args: argparse.Namespace) -> dict[str, int]:
    """Per-task step caps: an explicit ``--max-steps-<task>`` wins, else the task's episode length.

    The defaults used to be typed in by hand (easy 36, medium 60, hard 30) while the hard task runs
    150 steps, so a default hard collection stopped a fifth of the way in and never reached the
    terminal grader. Reading the registry keeps the defaults true if a task's length changes.
    """
    caps = {}
    for task in CAPPED_TASKS:
        explicit = getattr(args, f"max_steps_{task}")
        caps[task] = explicit if explicit is not None else TASK_REGISTRY[task].n_steps
    return caps


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect DBS trajectories with a fixed policy.")
    p.add_argument("--env-url", required=True, help="Base URL of the HF Space env.")
    p.add_argument(
        "--episodes",
        type=int,
        default=12,
        help="Number of episodes to roll out (0 returns an empty dataset without connecting).",
    )
    p.add_argument(
        "--policy",
        choices=SUPPORTED_POLICIES,
        default="heuristic",
        help="Which non-LLM policy to use.",
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["easy", "medium", "hard"],
        help="Curriculum tasks to cycle through.",
    )
    p.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Optional explicit seeds (cycled through). Omit for range(episodes); "
            "pass --seeds with no values for deterministic random seeds."
        ),
    )
    for task in CAPPED_TASKS:
        p.add_argument(
            f"--max-steps-{task}",
            type=int,
            default=None,
            help=f"Stop a {task} episode after this many steps. Default: the task's own episode "
            f"length ({TASK_REGISTRY[task].n_steps}), so the episode ends at its terminal grader.",
        )
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/baseline_traj"))
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    args = _parse_args()
    max_steps = _step_caps(args)

    try:
        dataset = collect_trajectories(
            env_url=args.env_url,
            episodes=args.episodes,
            policy=args.policy,
            tasks=args.tasks,
            seeds=args.seeds,
            max_steps_per_task=max_steps,
            output_dir=args.output_dir,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    print(f"Collecting {args.episodes} episodes | policy={args.policy} | tasks={args.tasks}")
    print(f"  env URL : {args.env_url}")
    print(f"  output  : {args.output_dir}")

    print("\nDataset summary:")
    for k, v in dataset.summary().items():
        print(f"  {k:>22} : {v}")

    print("\nOnline metrics:")
    for m in EvaluationSuite.online_metrics(list(dataset)):
        print(f"  {m.name:>24} : {m.value:.4f} {m.unit}")


if __name__ == "__main__":
    main()
