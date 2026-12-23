"""Constructor bounds and episode-local state of the PID baseline."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from parkinsons_Motor.policies.pid import PIDPolicy


def test_defaults_are_valid() -> None:
    policy = PIDPolicy()
    assert policy.max_step == 0.15
    assert policy.integral_limit == 2.0
    assert (policy.min_amp, policy.max_amp) == (0.10, 2.20)


@pytest.mark.parametrize("name", ["max_step", "integral_limit", "min_amp", "max_amp"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_bounds_are_rejected(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=rf"^{name} must be finite"):
        PIDPolicy(**{name: value})


@pytest.mark.parametrize("name", ["max_step", "integral_limit", "min_amp", "max_amp"])
def test_negative_bounds_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match=rf"^{name} must be >= 0"):
        PIDPolicy(**{name: -0.01})


def test_reversed_amplitude_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"^min_amp \(2\.0\) must be <= max_amp \(1\.0\)"):
        PIDPolicy(min_amp=2.0, max_amp=1.0)


def test_zero_and_equal_boundaries_are_allowed() -> None:
    policy = PIDPolicy(max_step=0.0, integral_limit=0.0, min_amp=1.0, max_amp=1.0)
    assert policy.max_step == 0.0
    assert policy.integral_limit == 0.0
    assert policy.min_amp == policy.max_amp == 1.0
    assert PIDPolicy(min_amp=0.0).min_amp == 0.0


def _obs(**values: float) -> Any:
    fields = {
        "beta_arv": 0.3,
        "tremor_arv": 0.3,
        "side_effect_load": 0.1,
        "target_output": 0.4,
    }
    return SimpleNamespace(**(fields | values))


def test_reset_clears_integral_derivative_and_slew_state() -> None:
    used = PIDPolicy()
    fresh = PIDPolicy()
    used.reset("easy", 0)
    fresh.reset("easy", 0)

    for beta, tremor, side in [(0.9, 0.8, 0.6), (0.2, 0.1, 0.0), (0.7, 0.9, 0.5)]:
        used.act(_obs(beta_arv=beta, tremor_arv=tremor, side_effect_load=side))

    assert used._integral != 0.0
    assert used._prev_err is not None
    assert used._last_amp is not None

    used.reset("hard", 5)

    assert used._integral == 0.0
    assert used._prev_err is None
    assert used._last_amp is None
    for _ in range(3):
        obs = _obs(beta_arv=0.6, tremor_arv=0.5, side_effect_load=0.2)
        assert used.act(obs) == fresh.act(obs)
