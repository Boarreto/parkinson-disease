"""Classical feedback controller (PID) baseline for closed-loop DBS.

Tracks a weighted beta/tremor symptom error with clamped integral (anti-windup),
derivative damping, linear side-effect back-off, and per-step slew-rate limiting.
Reads only deployable sensor fields (never ``obs.metadata``, ``obs.task_id``, or
``obs.event_schedule_summary``).

Gains were selected on held-out development seeds ``100-105`` (never touching the
leaderboard evaluation seeds ``0-9``).
"""

from __future__ import annotations

import math

from parkinsons_Motor.core.models import ParkinsonsMotorAction, ParkinsonsMotorObservation


class PIDPolicy:
    """Task-agnostic safety-aware PID controller on beta and tremor ARV.

    Structural bounds are checked in the constructor, so a bad value fails
    before the first action instead of silently reversing a clamp:

    * ``max_step`` (slew limit, mA/step) and ``integral_limit`` must be finite
      and ``>= 0``. Zero is allowed: ``max_step=0`` holds the first amplitude,
      ``integral_limit=0`` disables the integral term.
    * ``min_amp`` and ``max_amp`` must be finite, ``>= 0`` and
      ``min_amp <= max_amp``. Equal bounds are allowed and pin the amplitude.

    Gains and setpoints are not restricted here.
    """

    name = "pid"
    privileged = False
    description = (
        "Classical PID controller on beta/tremor error with anti-windup, "
        "side-effect back-off and 0.15 mA/step slew-rate limit."
    )

    def __init__(
        self,
        *,
        kp: float = 1.0,
        ki: float = 0.1,
        kd: float = 0.2,
        beta_setpoint: float = 0.20,
        tremor_setpoint: float = 0.10,
        base_amp: float = 1.30,
        side_gain: float = 1.50,
        side_threshold: float = 0.20,
        max_step: float = 0.15,
        min_amp: float = 0.10,
        max_amp: float = 2.20,
        integral_limit: float = 2.0,
        pulse_width: float = 0.10,
        frequency: float = 130.0,
        cmd_gain: float = 1.20,
    ) -> None:
        _check_non_negative("max_step", max_step)
        _check_non_negative("integral_limit", integral_limit)
        _check_non_negative("min_amp", min_amp)
        _check_non_negative("max_amp", max_amp)
        if min_amp > max_amp:
            raise ValueError(f"min_amp ({min_amp}) must be <= max_amp ({max_amp})")
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.beta_setpoint = beta_setpoint
        self.tremor_setpoint = tremor_setpoint
        self.base_amp = base_amp
        self.side_gain = side_gain
        self.side_threshold = side_threshold
        self.max_step = max_step
        self.min_amp = min_amp
        self.max_amp = max_amp
        self.integral_limit = integral_limit
        self.pulse_width = pulse_width
        self.frequency = frequency
        self.cmd_gain = cmd_gain
        self._integral = 0.0
        self._prev_err: float | None = None
        self._last_amp: float | None = None

    def reset(self, task_id: str, seed: int | None) -> None:
        del task_id, seed
        self._integral = 0.0
        self._prev_err = None
        self._last_amp = None

    def act(self, obs: ParkinsonsMotorObservation) -> ParkinsonsMotorAction:
        err = 0.7 * (obs.beta_arv - self.beta_setpoint) + 0.3 * (
            obs.tremor_arv - self.tremor_setpoint
        )
        deriv = 0.0 if self._prev_err is None else (err - self._prev_err)
        self._prev_err = err
        self._integral = max(
            -self.integral_limit,
            min(self.integral_limit, self._integral + err),
        )

        raw_amp = self.base_amp + self.kp * err + self.ki * self._integral + self.kd * deriv
        if obs.side_effect_load > self.side_threshold:
            raw_amp -= self.side_gain * (obs.side_effect_load - self.side_threshold)
        raw_amp = max(self.min_amp, min(self.max_amp, raw_amp))

        if self._last_amp is None:
            amp = raw_amp
        else:
            amp = max(
                self._last_amp - self.max_step,
                min(self._last_amp + self.max_step, raw_amp),
            )
        self._last_amp = amp

        cmd = max(-1.0, min(1.0, obs.target_output * self.cmd_gain))
        return ParkinsonsMotorAction(
            motor_command=cmd,
            dbs_amplitude=amp,
            dbs_pulse_width=self.pulse_width,
            dbs_frequency=self.frequency,
        )


# Output of evaluation/pid_search.py, also kept in outputs/search/pid_search.json.
TUNED_SETTINGS: dict[str, float] = {
    "kp": 0.1337,
    "ki": 0.3203,
    "kd": -0.2848,
    "beta_setpoint": 0.0554,
    "tremor_setpoint": 0.2101,
    "base_amp": 1.8113,
    "side_gain": 1.6331,
    "side_threshold": 0.1035,
    "max_step": 0.8178,
    "min_amp": 0.101,
    "max_amp": 1.2582,
    "integral_limit": 0.0,
    "pulse_width": 0.1501,
    "frequency": 138.7276,
    "cmd_gain": 1.176,
    "tremor_gain": 0.1921,
}


class TunedPIDPolicy(PIDPolicy):
    """``PIDPolicy`` with searched settings and a tremor-aware motor command.

    Tremor weakens the delivered motor command, so this asks for proportionally more.
    Unset settings come from ``TUNED_SETTINGS``, which was searched on ``hard`` with
    training seeds 1000-1031. The search left ``integral_limit`` at 0, so the integral
    term, and with it ``ki``, has no effect.
    """

    name = "pid_tuned"
    description = (
        "PIDPolicy with settings searched on hard training seeds and a tremor-aware motor command."
    )

    def __init__(self, **overrides: float) -> None:
        settings = {**TUNED_SETTINGS, **overrides}
        self.tremor_gain = settings.pop("tremor_gain")
        _check_non_negative("tremor_gain", self.tremor_gain)
        super().__init__(**settings)

    def act(self, obs: ParkinsonsMotorObservation) -> ParkinsonsMotorAction:
        action = super().act(obs)
        cmd = obs.target_output * self.cmd_gain * (1.0 + self.tremor_gain * obs.tremor_arv)
        return action.model_copy(update={"motor_command": max(-1.0, min(1.0, cmd))})


def _check_non_negative(name: str, value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is a finite number ``>= 0``."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
