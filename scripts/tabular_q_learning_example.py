"""CPU-only tabular Q-learning example for MotorAssistEnv (Issue #648).

SIMULATOR BENCHMARK ONLY: This script is a toy educational example running against a
research simulator. It is NOT treatment advice, clinical evidence, or a medical device.
Do not use MotorAssistEnv or any policy trained here to program real DBS hardware or
inform patient care.

Design summary
--------------
Observation discretization (deployable fields only; no privileged metadata or schedule):
    - ``beta_arv`` (clipped to [0.0, 1.0]), edges (0.2, 0.4, 0.6, 0.8) -> 5 bins
    - ``tremor_arv`` (clipped to [0.0, 1.0]), edges (0.2, 0.4, 0.6) -> 4 bins
    - ``side_effect_load`` (clipped to [0.0, 1.0]), edges (0.15, 0.35, 0.6) -> 4 bins
    Total discrete states: 5 * 4 * 4 = 80.

Action discretization (mapped into the Gymnasium Box(4) action space):
    - ``motor_command``: current ``target_output`` observation, clipped to [-1.0, 1.0]
    - ``dbs_amplitude_ma``: 8 discrete levels (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.6, 3.2) mA
    - ``dbs_pulse_width_ms``: fixed at 0.10 ms
    - ``dbs_frequency_hz``: fixed at 130.0 Hz
    Total discrete actions: 8.

Algorithm:
    Standard off-policy tabular Q-learning with epsilon-greedy exploration and linear
    epsilon decay from ``epsilon_start`` to ``epsilon_end``:
        Q[s, a] <- Q[s, a] + alpha * (r + gamma * max_a' Q[s', a'] * (1 - done) - Q[s, a])

Seeds:
    Training seeds (default: 1000..1299) are asserted strictly disjoint from evaluation
    seeds (default: 0..9, the standard leaderboard seeds).

Usage (from ``parkinsons_Motor/`` with no network or GPU required):
    uv run --no-sync python ../scripts/tabular_q_learning_example.py
    uv run --no-sync python ../scripts/tabular_q_learning_example.py --task medium --train-episodes 300
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

import parkinsons_Motor.gym_env  # noqa: F401  (registers MotorAssist/<task>-v0)
from parkinsons_Motor.gym_env import ACTION_HIGH, ACTION_LOW, OBS_FIELDS
from parkinsons_Motor.policies import make_policy, run_episode

DISCLAIMER = (
    "NOTICE: Simulator benchmark only — NOT treatment advice, clinical evidence, "
    "or a medical device."
)

# Observation feature indices from the Gymnasium wrapper contract.
OBS_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(OBS_FIELDS)}

# Observation discretization specification: (field_name, (low, high), interior_bin_edges).
STATE_BINS: tuple[tuple[str, tuple[float, float], tuple[float, ...]], ...] = (
    ("beta_arv", (0.0, 1.0), (0.2, 0.4, 0.6, 0.8)),  # 5 bins
    ("tremor_arv", (0.0, 1.0), (0.2, 0.4, 0.6)),  # 4 bins
    ("side_effect_load", (0.0, 1.0), (0.15, 0.35, 0.60)),  # 4 bins
)
BIN_COUNTS: tuple[int, ...] = tuple(len(edges) + 1 for _, _, edges in STATE_BINS)
NUM_STATES: int = int(np.prod(BIN_COUNTS))  # 5 * 4 * 4 = 80

# Action discretization specification.
DBS_AMPLITUDE_LEVELS: tuple[float, ...] = (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.6, 3.2)
FIXED_PULSE_WIDTH_MS: float = 0.10
FIXED_FREQUENCY_HZ: float = 130.0
NUM_ACTIONS: int = len(DBS_AMPLITUDE_LEVELS)

DEFAULT_BASELINE_POLICIES: tuple[str, ...] = ("no_dbs", "const_mid", "heuristic", "pid")


@dataclass(frozen=True)
class QLearningConfig:
    """Hyperparameters and seed split for tabular Q-learning."""

    task_id: str = "medium"
    reward_mode: str = "dense+terminal"
    alpha: float = 0.15
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    rng_seed: int = 42
    train_seeds: tuple[int, ...] = tuple(range(1000, 1300))
    eval_seeds: tuple[int, ...] = tuple(range(10))


@dataclass(frozen=True)
class PolicySummary:
    """Aggregated evaluation metrics over a fixed set of held-out seeds."""

    name: str
    mean_score: float
    pass_rate: float
    mean_reward: float
    n_episodes: int


def assert_disjoint_seeds(train_seeds: Sequence[int], eval_seeds: Sequence[int]) -> None:
    """Raise ``ValueError`` if training and evaluation seeds share any element."""
    if not train_seeds:
        raise ValueError("train_seeds must not be empty")
    if not eval_seeds:
        raise ValueError("eval_seeds must not be empty")
    overlap = sorted(set(train_seeds) & set(eval_seeds))
    if overlap:
        raise ValueError(
            f"Training and evaluation seeds must be strictly disjoint; overlap={overlap}"
        )


def parse_seed_range(raw: str) -> tuple[int, ...]:
    """Parse ``start-end`` (inclusive) or a single integer / comma-separated list of seeds."""
    seeds: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if end < start:
                raise argparse.ArgumentTypeError(f"Invalid seed range {token!r}: end < start")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(token))
    if not seeds:
        raise argparse.ArgumentTypeError(f"No seeds parsed from {raw!r}")
    return tuple(seeds)


def discretize_observation(obs: np.ndarray) -> int:
    """Map a continuous MotorAssistGymEnv observation vector to a state index in [0, NUM_STATES)."""
    state_id = 0
    for (field_name, (low, high), edges), n_bins in zip(STATE_BINS, BIN_COUNTS):
        raw_val = float(obs[OBS_INDEX[field_name]])
        clipped = float(np.clip(raw_val, low, high))
        bin_idx = int(np.digitize(clipped, edges, right=False))
        state_id = state_id * n_bins + bin_idx
    return state_id


def action_index_to_env_action(action_idx: int, obs: np.ndarray) -> np.ndarray:
    """Map a discrete action index in [0, NUM_ACTIONS) to a valid Box(4) action vector."""
    if not (0 <= action_idx < NUM_ACTIONS):
        raise ValueError(f"action_idx must be in [0, {NUM_ACTIONS}), got {action_idx}")
    target = float(obs[OBS_INDEX["target_output"]])
    motor_cmd = float(np.clip(target, ACTION_LOW[0], ACTION_HIGH[0]))
    dbs_amp = float(np.clip(DBS_AMPLITUDE_LEVELS[action_idx], ACTION_LOW[1], ACTION_HIGH[1]))
    pulse_width = float(np.clip(FIXED_PULSE_WIDTH_MS, ACTION_LOW[2], ACTION_HIGH[2]))
    frequency = float(np.clip(FIXED_FREQUENCY_HZ, ACTION_LOW[3], ACTION_HIGH[3]))
    return np.array([motor_cmd, dbs_amp, pulse_width, frequency], dtype=np.float32)


def epsilon_for_episode(episode_idx: int, n_episodes: int, start: float, end: float) -> float:
    """Linear epsilon decay from ``start`` (episode 0) to ``end`` (last episode)."""
    if n_episodes <= 1:
        return float(end)
    frac = min(1.0, max(0.0, episode_idx / (n_episodes - 1)))
    return float(start + frac * (end - start))


def train_q_learning(config: QLearningConfig) -> np.ndarray:
    """Train a tabular Q-table on ``config.train_seeds`` and return shape (NUM_STATES, NUM_ACTIONS)."""
    assert_disjoint_seeds(config.train_seeds, config.eval_seeds)
    rng = np.random.default_rng(config.rng_seed)
    q_table = np.zeros((NUM_STATES, NUM_ACTIONS), dtype=np.float64)

    env = gym.make(f"MotorAssist/{config.task_id}-v0", reward_mode=config.reward_mode)
    try:
        n_episodes = len(config.train_seeds)
        for ep_idx, seed in enumerate(config.train_seeds):
            epsilon = epsilon_for_episode(
                ep_idx, n_episodes, config.epsilon_start, config.epsilon_end
            )
            obs, _ = env.reset(seed=int(seed))
            state = discretize_observation(obs)
            done = False
            while not done:
                if rng.random() < epsilon:
                    action_idx = int(rng.integers(NUM_ACTIONS))
                else:
                    action_idx = int(np.argmax(q_table[state]))
                env_action = action_index_to_env_action(action_idx, obs)
                next_obs, reward, terminated, truncated, _ = env.step(env_action)
                done = terminated or truncated
                next_state = discretize_observation(next_obs)

                best_next = 0.0 if done else float(np.max(q_table[next_state]))
                td_target = float(reward) + config.gamma * best_next
                q_table[state, action_idx] += config.alpha * (
                    td_target - q_table[state, action_idx]
                )

                obs = next_obs
                state = next_state
    finally:
        env.close()
    return q_table


def evaluate_q_table(
    q_table: np.ndarray,
    task_id: str,
    eval_seeds: Sequence[int],
    *,
    name: str = "q_learning",
) -> PolicySummary:
    """Evaluate a greedy tabular policy on ``eval_seeds`` using the Gymnasium wrapper."""
    env = gym.make(f"MotorAssist/{task_id}-v0", reward_mode="dense")
    scores: list[float] = []
    passes: list[bool] = []
    rewards: list[float] = []
    try:
        for seed in eval_seeds:
            obs, _ = env.reset(seed=int(seed))
            total_reward = 0.0
            done = False
            while not done:
                state = discretize_observation(obs)
                action_idx = int(np.argmax(q_table[state]))
                obs, reward, terminated, truncated, info = env.step(
                    action_index_to_env_action(action_idx, obs)
                )
                total_reward += float(reward)
                done = terminated or truncated
            scores.append(float(info["grader_score"]))
            passes.append(bool(info["episode_success"]))
            rewards.append(total_reward)
    finally:
        env.close()
    return PolicySummary(
        name=name,
        mean_score=float(np.mean(scores)),
        pass_rate=float(np.mean(passes)),
        mean_reward=float(np.mean(rewards)),
        n_episodes=len(scores),
    )


def evaluate_random_discrete(
    task_id: str,
    eval_seeds: Sequence[int],
    *,
    rng_seed: int = 0,
    name: str = "random_discrete",
) -> PolicySummary:
    """Evaluate a uniform random policy over the same discrete actions on ``eval_seeds``."""
    rng = np.random.default_rng(rng_seed)
    env = gym.make(f"MotorAssist/{task_id}-v0", reward_mode="dense")
    scores: list[float] = []
    passes: list[bool] = []
    rewards: list[float] = []
    try:
        for seed in eval_seeds:
            obs, _ = env.reset(seed=int(seed))
            total_reward = 0.0
            done = False
            while not done:
                action_idx = int(rng.integers(NUM_ACTIONS))
                obs, reward, terminated, truncated, info = env.step(
                    action_index_to_env_action(action_idx, obs)
                )
                total_reward += float(reward)
                done = terminated or truncated
            scores.append(float(info["grader_score"]))
            passes.append(bool(info["episode_success"]))
            rewards.append(total_reward)
    finally:
        env.close()
    return PolicySummary(
        name=name,
        mean_score=float(np.mean(scores)),
        pass_rate=float(np.mean(passes)),
        mean_reward=float(np.mean(rewards)),
        n_episodes=len(scores),
    )


def evaluate_repo_baseline(
    policy_name: str,
    task_id: str,
    eval_seeds: Sequence[int],
) -> PolicySummary:
    """Evaluate an existing registered repository policy on ``eval_seeds``."""
    scores: list[float] = []
    passes: list[bool] = []
    rewards: list[float] = []
    for seed in eval_seeds:
        result = run_episode(make_policy(policy_name), task_id, seed=int(seed))
        scores.append(result.score)
        passes.append(result.success)
        rewards.append(result.total_reward)
    return PolicySummary(
        name=policy_name,
        mean_score=float(np.mean(scores)),
        pass_rate=float(np.mean(passes)),
        mean_reward=float(np.mean(rewards)),
        n_episodes=len(scores),
    )


def run_benchmark(
    config: QLearningConfig,
    *,
    baselines: Sequence[str] = DEFAULT_BASELINE_POLICIES,
) -> tuple[np.ndarray, list[PolicySummary]]:
    """Train Q-learning on ``config.train_seeds`` and compare against baselines on ``eval_seeds``."""
    assert_disjoint_seeds(config.train_seeds, config.eval_seeds)
    q_table = train_q_learning(config)
    summaries = [
        evaluate_q_table(q_table, config.task_id, config.eval_seeds),
        evaluate_random_discrete(config.task_id, config.eval_seeds, rng_seed=config.rng_seed),
    ]
    for policy_name in baselines:
        summaries.append(evaluate_repo_baseline(policy_name, config.task_id, config.eval_seeds))
    return q_table, summaries


def format_summary_table(summaries: Sequence[PolicySummary]) -> str:
    """Format evaluation summaries as a Markdown table."""
    lines = [
        "| Policy | Mean Grader Score | Pass Rate | Mean Dense Reward | Episodes |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item.name} | {item.mean_score:.3f} | {100.0 * item.pass_rate:5.1f}% "
            f"| {item.mean_reward:+.2f} | {item.n_episodes} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default="medium", help="Task ID (default: medium)")
    parser.add_argument(
        "--reward-mode",
        default="dense+terminal",
        choices=("dense", "dense+terminal", "terminal"),
        help="Training reward mode (default: dense+terminal)",
    )
    parser.add_argument(
        "--train-seeds",
        type=parse_seed_range,
        default=tuple(range(1000, 1300)),
        help="Training seeds, e.g. 1000-1299 (must be disjoint from --eval-seeds)",
    )
    parser.add_argument(
        "--eval-seeds",
        type=parse_seed_range,
        default=tuple(range(10)),
        help="Held-out evaluation seeds, e.g. 0-9 (default: leaderboard seeds)",
    )
    parser.add_argument("--alpha", type=float, default=0.15, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Initial epsilon")
    parser.add_argument("--epsilon-end", type=float, default=0.05, help="Final epsilon")
    parser.add_argument("--rng-seed", type=int, default=42, help="NumPy RNG seed")
    args = parser.parse_args(argv)

    config = QLearningConfig(
        task_id=args.task,
        reward_mode=args.reward_mode,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        rng_seed=args.rng_seed,
        train_seeds=args.train_seeds,
        eval_seeds=args.eval_seeds,
    )
    assert_disjoint_seeds(config.train_seeds, config.eval_seeds)

    print(DISCLAIMER)
    print(
        f"Task: {config.task_id} | States: {NUM_STATES} {BIN_COUNTS} | Actions: {NUM_ACTIONS} "
        f"(DBS mA: {DBS_AMPLITUDE_LEVELS})"
    )
    print(
        f"Algorithm: Tabular Q-learning (reward_mode={config.reward_mode}, "
        f"alpha={config.alpha}, gamma={config.gamma}, "
        f"epsilon={config.epsilon_start}->{config.epsilon_end}, rng_seed={config.rng_seed})"
    )
    print(
        f"Seeds: train={config.train_seeds[0]}..{config.train_seeds[-1]} "
        f"({len(config.train_seeds)} eps) | "
        f"eval={config.eval_seeds[0]}..{config.eval_seeds[-1]} "
        f"({len(config.eval_seeds)} eps) | disjoint=True\n"
    )

    _, summaries = run_benchmark(config)
    print(format_summary_table(summaries))
    print(f"\n{DISCLAIMER}")


if __name__ == "__main__":
    main()
