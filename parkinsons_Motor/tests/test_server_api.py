"""HTTP API tests for the OpenEnv server (what the Hugging Face Space serves)."""

import pytest
from fastapi.testclient import TestClient

from parkinsons_Motor.server.app import app

VALID_ACTION = {"motor_command": 0.0, "dbs_amplitude": 1.0, "dbs_pulse_width": 0.13}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_metadata_describes_this_environment(client) -> None:
    from importlib.metadata import version

    metadata = client.get("/metadata").json()
    assert metadata["name"] == "MotorAssistEnv"
    assert metadata["version"] == version("openenv-parkinsons_Motor")
    assert "Deep Brain Stimulation" in metadata["description"]
    assert metadata["documentation_url"].startswith("https://github.com/")


def test_schema_describes_action_and_observation(client) -> None:
    schema = client.get("/schema").json()
    action_fields = set(schema["action"]["properties"])
    assert {"motor_command", "dbs_amplitude", "dbs_pulse_width", "dbs_frequency"} <= action_fields
    observation_fields = set(schema["observation"]["properties"])
    assert {"beta_arv", "tremor_arv", "force_preserved", "grader_score"} <= observation_fields


def test_reset_returns_initial_observation(client) -> None:
    body = client.post("/reset", json={"task_id": "easy", "seed": 0}).json()
    assert set(body) >= {"observation", "reward", "done"}
    assert body["done"] is False
    assert 0.0 <= body["observation"]["beta_arv"] <= 1.0


def test_reset_with_same_seed_is_reproducible_over_http(client) -> None:
    first = client.post("/reset", json={"task_id": "hard", "seed": 7}).json()
    second = client.post("/reset", json={"task_id": "hard", "seed": 7}).json()
    assert first["observation"] == second["observation"]


def test_step_accepts_a_valid_action(client) -> None:
    client.post("/reset", json={"task_id": "easy", "seed": 0})
    response = client.post("/step", json={"action": VALID_ACTION})
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {"observation", "reward", "done"}
    assert isinstance(body["reward"], float)


@pytest.mark.parametrize(
    "action",
    [
        {**VALID_ACTION, "dbs_amplitude": 9.0},
        {**VALID_ACTION, "dbs_pulse_width": 0.5},
        {**VALID_ACTION, "dbs_frequency": 20.0},
        {**VALID_ACTION, "unexpected_field": 1},
    ],
)
def test_step_rejects_invalid_actions_with_422(client, action) -> None:
    response = client.post("/step", json={"action": action})
    assert response.status_code == 422


def test_viewer_serves_html_or_build_instructions(client) -> None:
    # 200 when the WASM bundle is built, otherwise a 503 page explaining how to build it.
    response = client.get("/viewer")
    assert response.status_code in (200, 503)
    assert response.headers["content-type"].startswith("text/html")


def test_startup_prewarms_calibration_through_the_lifespan(monkeypatch) -> None:
    from parkinsons_Motor.server import app as app_module

    calls = []

    async def fake_prewarm() -> None:
        calls.append("prewarm")

    monkeypatch.setattr(app_module, "_prewarm_calibration", fake_prewarm)
    with TestClient(app) as test_client:
        assert calls == ["prewarm"]
        assert test_client.get("/health").status_code == 200
