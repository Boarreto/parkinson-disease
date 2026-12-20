"""End-to-end: the published Python client against a real local server.

Starts ``uvicorn`` on a free localhost port, drives an episode through
``ParkinsonsMotorEnv`` (WebSocket), and checks every observation matches an
in-process run with the same seed. This catches fields the client forgets
to parse, since it maps them by hand with defaults.
"""

from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from parkinsons_Motor import ParkinsonsMotorEnv
from parkinsons_Motor.core.models import ParkinsonsMotorAction, ParkinsonsMotorObservation
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

ACTIONS = [
    ParkinsonsMotorAction(motor_command=0.2, dbs_amplitude=amp, dbs_pulse_width=0.13)
    for amp in (0.5, 1.0, 1.5, 2.0, 1.2, 0.8)
]
COMPARED_EXCLUDE = {"metadata"}  # the OpenEnv envelope strips metadata by design


def comparable(obs) -> dict:
    return obs.model_dump(exclude=COMPARED_EXCLUDE)


def test_client_episode_matches_in_process_episode(server_url: str) -> None:
    local = ParkinsonsMotorEnvironment()
    expected = [comparable(local.reset(task_id="medication_interaction", seed=21))]
    expected += [comparable(local.step(action)) for action in ACTIONS]

    with ParkinsonsMotorEnv(base_url=server_url).sync() as client:
        result = client.reset(task_id="medication_interaction", seed=21)
        received = [comparable(result.observation)]
        for action in ACTIONS:
            result = client.step(action)
            received.append(comparable(result.observation))

    assert received == expected


def _offline_client() -> ParkinsonsMotorEnv:
    return ParkinsonsMotorEnv(base_url="http://localhost:0")


def test_parse_state_empty_payload() -> None:
    state = _offline_client()._parse_state({})
    assert isinstance(state, State)
    assert state.episode_id is None
    assert state.step_count == 0


def test_parse_state_full_payload() -> None:
    state = _offline_client()._parse_state({"episode_id": "ep-42", "step_count": 17})
    assert isinstance(state, State)
    assert state.episode_id == "ep-42"
    assert state.step_count == 17


def test_parse_result_empty_payload() -> None:
    result = _offline_client()._parse_result({})
    assert isinstance(result, StepResult)
    assert result.reward is None
    assert result.done is False

    obs = result.observation
    assert isinstance(obs, ParkinsonsMotorObservation)
    # neural state
    assert obs.beta_arv == 0.0
    assert obs.tremor_arv == 0.0
    assert obs.semg_arv == 0.0
    # disease state
    assert obs.disease_severity == 0.0
    assert obs.beta_suppression == 0.0
    assert obs.beta_trend == 0.0
    assert obs.tremor_trend == 0.0
    assert obs.side_effect_rate == 0.0
    # motor output
    assert obs.force_amplitude == 0.0
    assert obs.force_preserved == 0.0
    assert obs.target_output == 0.0
    assert obs.effective_motor_output == 0.0
    assert obs.task_error == 0.0
    assert obs.tracking_accuracy == 0.0
    # DBS state
    assert obs.dbs_amplitude_ma == 0.0
    assert obs.dbs_pulse_width_ms == 0.06
    assert obs.dbs_entrainment == 0.0
    assert obs.recent_dbs_avg_ma == 0.0
    assert obs.recent_dbs_avg_pw_ms == 0.06
    assert obs.side_effect_load == 0.0
    assert obs.action_smoothness_cost == 0.0
    assert obs.dbs_constraint_violation == 0.0
    assert obs.sim_time_s == 0.0
    # extended physiological signals
    assert obs.gamma_arv == 0.0
    assert obs.medication_phase == 0.5
    assert obs.battery_drain_rate == 0.0
    assert obs.stim_washout == 0.0
    # task & grader
    assert obs.task_id == "hard"
    assert obs.grader_score == -1.0
    assert obs.episode_success is False
    # diagnostic surfaces
    assert obs.grader_components == {}
    assert obs.active_events == []
    assert obs.event_schedule_summary == []
    # base fields
    assert obs.done is False
    assert obs.reward is None
    assert obs.metadata == {}


def test_parse_result_full_payload() -> None:
    obs_payload = {
        # neural state
        "beta_arv": 0.42,
        "tremor_arv": 0.31,
        "semg_arv": 0.55,
        # disease state
        "disease_severity": 0.36,
        "beta_suppression": 0.58,
        "beta_trend": -0.07,
        "tremor_trend": -0.04,
        "side_effect_rate": 0.02,
        # motor output
        "force_amplitude": 45123.5,
        "force_preserved": 0.76,
        "target_output": 0.35,
        "effective_motor_output": 0.29,
        "task_error": 0.06,
        "tracking_accuracy": 0.97,
        # DBS state
        "dbs_amplitude_ma": 1.85,
        "dbs_pulse_width_ms": 0.14,
        "dbs_entrainment": 0.63,
        "recent_dbs_avg_ma": 1.72,
        "recent_dbs_avg_pw_ms": 0.12,
        "side_effect_load": 0.24,
        "action_smoothness_cost": 0.05,
        "dbs_constraint_violation": 0.01,
        "sim_time_s": 11.42,
        # extended physiological signals
        "gamma_arv": 0.18,
        "medication_phase": 0.82,
        "battery_drain_rate": 0.33,
        "stim_washout": 0.47,
        # task & grader
        "task_id": "medication_interaction",
        "grader_score": 0.88,
        "episode_success": True,
        # diagnostic surfaces
        "grader_components": {"force": 0.9, "safety": 0.85},
        "active_events": ["dyskinesia_spike"],
        "event_schedule_summary": [
            {"event_id": "dyskinesia_spike", "start_step": 10, "end_step": 20, "intensity": 0.5}
        ],
        # base metadata
        "metadata": {"source": "unit-test"},
    }
    payload = {
        "observation": obs_payload,
        "reward": 1.25,
        "done": True,
    }

    result = _offline_client()._parse_result(payload)
    assert isinstance(result, StepResult)
    assert result.reward == 1.25
    assert result.done is True

    obs = result.observation
    assert isinstance(obs, ParkinsonsMotorObservation)
    assert obs.done is True
    assert obs.reward == 1.25
    for field_name, expected_value in obs_payload.items():
        assert getattr(obs, field_name) == expected_value
    assert obs.active_events is not obs_payload["active_events"]
    assert obs.event_schedule_summary is not obs_payload["event_schedule_summary"]
