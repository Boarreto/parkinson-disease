"""The Gymnasium wrapper matches the environment it wraps and hides privileged state."""

import warnings

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from parkinsons_Motor import gym_env  # noqa: E402
from parkinsons_Motor.policies import make_policy, run_episode  # noqa: E402
from parkinsons_Motor.tasks.registry import TASK_REGISTRY  # noqa: E402

TASKS = sorted({t.task_id for t in TASK_REGISTRY.values()})


@pytest.mark.parametrize("task_id", TASKS)
def test_every_task_is_registered_and_passes_the_gymnasium_checker(task_id):
    env = gym.make(f"MotorAssist/{task_id}-v0", rescale_actions=True)
    # The observations are unbounded by design (docs/RL.md); the checker only advises on it.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Box observation space (minimum|maximum).*")
        check_env(env.unwrapped, skip_render_check=True)


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_random_episode_stays_finite_and_has_the_task_length(task_id):
    env = gym_env.MotorAssistGymEnv(task_id)
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    steps, terminated = 0, False
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs) and np.isfinite(obs).all()
        assert np.isfinite(reward) and not truncated
        steps += 1
    assert steps == TASK_REGISTRY[task_id].n_steps
    assert obs[-1] == 1.0 and 0.0 <= info["grader_score"] <= 1.0


def _wrapper_rollout(policy_name, task_id, seed, reward_mode="dense"):
    policy = make_policy(policy_name)
    env = gym_env.MotorAssistGymEnv(task_id, reward_mode=reward_mode)
    env.reset(seed=seed)
    policy.reset(task_id, seed)
    obs, rewards, terminated = env._env._last_obs_for_test, [], False
    while not terminated:
        action = policy.act(obs)
        vec = [
            action.motor_command,
            action.dbs_amplitude,
            action.dbs_pulse_width,
            action.dbs_frequency,
        ]
        _, reward, terminated, _, info = env.step(np.asarray(vec, dtype=np.float32))
        obs = env._env._last_obs_for_test
        rewards.append(reward)
    return rewards, info


@pytest.fixture(autouse=True)
def _expose_last_observation(monkeypatch):
    """Let the parity test drive a scripted policy, which needs the full observation object."""
    reset, step = (
        gym_env.ParkinsonsMotorEnvironment.reset,
        gym_env.ParkinsonsMotorEnvironment.step,
    )

    def keep(fn):
        def wrapped(self, *args, **kwargs):
            self._last_obs_for_test = fn(self, *args, **kwargs)
            return self._last_obs_for_test

        return wrapped

    monkeypatch.setattr(gym_env.ParkinsonsMotorEnvironment, "reset", keep(reset))
    monkeypatch.setattr(gym_env.ParkinsonsMotorEnvironment, "step", keep(step))


@pytest.mark.parametrize("task_id", ["easy", "hard"])
def test_wrapper_reproduces_run_episode(task_id):
    expected = run_episode(make_policy("heuristic"), task_id, seed=3)
    rewards, info = _wrapper_rollout("heuristic", task_id, 3)
    assert sum(rewards) == pytest.approx(expected.total_reward, abs=1e-6)
    assert info["grader_score"] == pytest.approx(expected.score, abs=1e-6)


def test_reward_modes():
    dense, info = _wrapper_rollout("const_mid", "easy", 1, "dense")
    terminal, _ = _wrapper_rollout("const_mid", "easy", 1, "terminal")
    both, _ = _wrapper_rollout("const_mid", "easy", 1, "dense+terminal")
    assert terminal[:-1] == [0.0] * (len(terminal) - 1)
    assert terminal[-1] == pytest.approx(info["grader_score"])
    assert both == pytest.approx([*dense[:-1], dense[-1] + info["grader_score"]])


def test_observation_ignores_the_hidden_ground_truth():
    env = gym_env.MotorAssistGymEnv("easy")
    env.reset(seed=0)
    obs = env._env._last_obs_for_test
    before = gym_env.encode_observation(obs, 0, 36)
    obs.metadata["ground_truth_dbs_ma"] = 99.0
    assert np.array_equal(before, gym_env.encode_observation(obs, 0, 36))
    assert (
        "metadata" not in gym_env.OBS_FIELDS and "event_schedule_summary" not in gym_env.OBS_FIELDS
    )


def test_rescaled_actions_map_onto_the_bounds():
    low = gym_env.to_action(-np.ones(4), rescaled=True)
    high = gym_env.to_action(np.ones(4), rescaled=True)
    assert (low.motor_command, low.dbs_amplitude, low.dbs_pulse_width, low.dbs_frequency) == (
        pytest.approx(-1.0),
        pytest.approx(0.0),
        pytest.approx(0.06),
        pytest.approx(60.0),
    )
    assert (high.dbs_amplitude, high.dbs_frequency) == (pytest.approx(5.0), pytest.approx(185.0))
    out_of_range = gym_env.to_action(np.array([9.0, -3.0, 1.0, 1000.0]))
    assert out_of_range.dbs_amplitude == 0.0 and out_of_range.dbs_frequency == 185.0


def test_unseeded_wrapper_is_reproducible_from_its_own_seed():
    a = gym_env.MotorAssistGymEnv("medium")
    b = gym_env.MotorAssistGymEnv("medium")
    a.reset(seed=7)
    b.reset(seed=7)
    first_a, _ = a.reset()
    first_b, _ = b.reset()
    assert np.array_equal(first_a, first_b)


def test_ansi_render_mode_passes_the_gymnasium_checker():
    env = gym.make("MotorAssist/easy-v0", render_mode="ansi", rescale_actions=True)
    assert env.unwrapped.render_mode == "ansi"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Box observation space (minimum|maximum).*")
        check_env(env.unwrapped)


def test_ansi_render_describes_the_last_step():
    env = gym_env.MotorAssistGymEnv("easy", render_mode="ansi")
    env.reset(seed=0)
    obs = env._env._last_obs_for_test
    assert env.render() == (
        f"step 0/36 | action - | beta {obs.beta_arv:.3f} | tremor {obs.tremor_arv:.3f} | "
        f"side_effect_load {obs.side_effect_load:.3f} | reward -"
    )

    _, reward, _, _, _ = env.step(np.array([0.1, 0.8, 0.10, 130.0]))
    obs = env._env._last_obs_for_test
    text = env.render()
    assert isinstance(text, str) and "\n" not in text
    assert text == (
        f"step 1/36 | amp 0.80 mA, pw 0.10 ms, freq 130 Hz | beta {obs.beta_arv:.3f} | "
        f"tremor {obs.tremor_arv:.3f} | side_effect_load {obs.side_effect_load:.3f} | "
        f"reward {reward:+.3f}"
    )


def test_render_shows_the_stimulation_the_environment_applied():
    env = gym_env.MotorAssistGymEnv("easy", render_mode="ansi")
    env.reset(seed=0)
    # The wrapper clips this to 5 mA / 0.20 ms / 60 Hz; easy's limits then clip it further.
    obs_vector, *_ = env.step(np.array([0.0, 9.0, 0.5, 20.0]))
    obs = env._env._last_obs_for_test
    amp, pw = obs.dbs_amplitude_ma, obs.dbs_pulse_width_ms
    assert amp < 5.0 and pw < 0.20
    assert obs_vector[gym_env.OBS_FIELDS.index("dbs_amplitude_ma")] == pytest.approx(amp)
    assert (
        f"amp {amp:.2f} mA, pw {pw:.2f} ms, freq 60 Hz (clipped from amp 5.00 mA, pw 0.20 ms)"
        in env.render()
    )


def test_render_omits_the_request_when_nothing_was_clipped():
    env = gym_env.MotorAssistGymEnv("easy", render_mode="ansi")
    env.reset(seed=0)
    env.step(np.array([0.1, 0.8, 0.10, 130.0]))
    assert "clipped" not in env.render()


def test_rendering_is_off_by_default():
    env = gym.make("MotorAssist/easy-v0")
    assert env.unwrapped.render_mode is None
    env.reset(seed=0)
    assert env.unwrapped.render() is None


def test_unknown_render_mode_is_rejected():
    with pytest.raises(ValueError, match="render_mode"):
        gym_env.MotorAssistGymEnv("easy", render_mode="human")
