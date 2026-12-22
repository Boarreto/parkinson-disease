"""Clinical event scheduling: schedules are well-formed, seeded, and drive active_events."""

from pathlib import Path

import pytest
import yaml

from parkinsons_Motor.core.events import schedule_overrides
from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

MANIFEST = Path(__file__).resolve().parents[1] / "openenv.yaml"
PUBLIC_TASKS = [task["id"] for task in yaml.safe_load(MANIFEST.read_text())["tasks"]]
SEEDS = (0, 11, 42)


def schedule(task_id: str, seed: int) -> tuple[list[dict], int]:
    obs = ParkinsonsMotorEnvironment().reset(task_id=task_id, seed=seed)
    return list(obs.event_schedule_summary), obs.metadata["episode_steps"]


@pytest.mark.parametrize("task_id", PUBLIC_TASKS)
@pytest.mark.parametrize("seed", SEEDS)
def test_schedule_is_well_formed(task_id: str, seed: int) -> None:
    events, n_steps = schedule(task_id, seed)
    for event in events:
        assert 0 <= event["start_step"] < event["end_step"] <= n_steps, event
        assert 0.0 < event["intensity"] <= 1.0, event


@pytest.mark.parametrize("task_id", PUBLIC_TASKS)
def test_schedule_is_determined_by_the_seed(task_id: str) -> None:
    assert schedule(task_id, 5) == schedule(task_id, 5)


def test_some_tasks_schedule_events() -> None:
    # Guards the other tests from passing vacuously if scheduling stopped working.
    assert any(schedule(t, s)[0] for t in PUBLIC_TASKS for s in SEEDS)


@pytest.mark.parametrize("task_id", ["hard", "exercise_bout", "medication_interaction"])
@pytest.mark.parametrize("seed", SEEDS)
def test_active_events_follow_the_schedule(task_id: str, seed: int) -> None:
    """An event scheduled (start, end) is active on steps start+1 .. end."""
    env = ParkinsonsMotorEnvironment()
    obs = env.reset(task_id=task_id, seed=seed)
    events = list(obs.event_schedule_summary)
    while not obs.done:
        obs = env.step(
            ParkinsonsMotorAction(
                motor_command=obs.target_output, dbs_amplitude=1.0, dbs_pulse_width=0.13
            )
        )
        step = obs.metadata["step"]
        expected = {e["event_type"] for e in events if e["start_step"] < step <= e["end_step"]}
        assert set(obs.active_events) == expected, f"step {step}"


# ---------------------------------------------------------------------------
# schedule_overrides boundary tests (Issue #399)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        # Boundary at progress = 0.40 (awake -> wind-down).
        # Current behavior: key presence switches abruptly from {} to explicit
        # 1.0 multipliers at step 40.
        (39, {}),
        (40, {"tremor_target_mult": 1.0, "beta_target_mult": 1.0}),
        (
            41,
            {
                "tremor_target_mult": 1.0 - 0.10 * ((0.41 - 0.40) / 0.25),
                "beta_target_mult": 1.0 - 0.15 * ((0.41 - 0.40) / 0.25),
            },
        ),
        # Boundary at progress = 0.65 (wind-down -> sleep).
        # Current behavior: values are continuous (approaching 0.90 / 0.85) with
        # a slope change at step 65.
        (
            64,
            {
                "tremor_target_mult": 1.0 - 0.10 * ((0.64 - 0.40) / 0.25),
                "beta_target_mult": 1.0 - 0.15 * ((0.64 - 0.40) / 0.25),
            },
        ),
        (65, {"tremor_target_mult": 0.90, "beta_target_mult": 0.85}),
        (
            66,
            {
                "tremor_target_mult": 0.90 - 0.20 * ((0.66 - 0.65) / 0.35),
                "beta_target_mult": 0.85 - 0.20 * ((0.66 - 0.65) / 0.35),
            },
        ),
        # Final step (progress = 1.0).
        (100, {"tremor_target_mult": 0.70, "beta_target_mult": 0.65}),
    ],
)
def test_nocturnal_schedule_overrides_boundaries(
    step: int,
    expected: dict[str, float],
) -> None:
    """Nocturnal overrides match piecewise formulas at 40%, 65%, and final step."""
    actual = schedule_overrides("nocturnal", step=step, n_steps=101)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        # Boundary at progress = 0.25 (flat 0.60 mA ceiling -> linear ramp).
        (24, {"amplitude_ceiling_abs_ma": 0.60}),
        (25, {"amplitude_ceiling_abs_ma": 0.60}),
        (
            26,
            {"amplitude_ceiling_abs_ma": 0.60 + (1.0 - 0.60) * ((0.26 - 0.25) / 0.15)},
        ),
        # Boundary at progress = 0.40 (linear ramp -> no override).
        # Current behavior: the ramp targets a fixed 1.0 mA ceiling through
        # step 39 and abruptly drops the override key at step 40 (discontinuous
        # whenever the task's max amplitude differs from 1.0 mA).
        (
            39,
            {"amplitude_ceiling_abs_ma": 0.60 + (1.0 - 0.60) * ((0.39 - 0.25) / 0.15)},
        ),
        (40, {}),
        (41, {}),
        # Final step (progress = 1.0).
        (100, {}),
    ],
)
def test_surgical_microlesion_schedule_overrides_boundaries(
    step: int,
    expected: dict[str, float],
) -> None:
    """Surgical microlesion overrides match piecewise formulas at 25%, 40%, and final step."""
    actual = schedule_overrides("surgical_microlesion", step=step, n_steps=101)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    ("schedule_id", "step", "expected"),
    [
        ("nocturnal", 0, {}),
        ("nocturnal", 1, {"tremor_target_mult": 0.70, "beta_target_mult": 0.65}),
        ("surgical_microlesion", 0, {"amplitude_ceiling_abs_ma": 0.60}),
        ("surgical_microlesion", 1, {}),
    ],
)
def test_schedule_overrides_single_step(
    schedule_id: str,
    step: int,
    expected: dict[str, float],
) -> None:
    """With n_steps=1, denominator clamps to 1 so progress equals step."""
    actual = schedule_overrides(schedule_id, step=step, n_steps=1)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    ("schedule_id", "step", "n_steps"),
    [
        (None, 50, 101),
        ("", 50, 101),
        ("unknown_schedule", 50, 101),
        ("nocturnal", 0, 0),
        ("nocturnal", 10, -5),
        ("surgical_microlesion", 0, 0),
        ("surgical_microlesion", 10, -5),
    ],
)
def test_schedule_overrides_noop_inputs(
    schedule_id: str | None,
    step: int,
    n_steps: int,
) -> None:
    """Missing/unknown schedules and non-positive episode lengths return {}."""
    assert schedule_overrides(schedule_id, step=step, n_steps=n_steps) == {}
