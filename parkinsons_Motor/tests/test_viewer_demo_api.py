"""The viewer's demo API: start a session, stream it as server-sent events, stop it."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from parkinsons_Motor.demo.agent_runner import DemoConfig
from parkinsons_Motor.server import app as server_app
from parkinsons_Motor.server.app import app


@pytest.fixture
def client(monkeypatch):
    # Without credentials the demo uses its local heuristic controller (no network).
    for var in ("OPENAI_API_KEY", "API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    with TestClient(app) as test_client:
        yield test_client


def read_events(client, session_id: str) -> list[tuple[str, dict]]:
    events, current = [], None
    with client.stream("GET", f"/viewer/api/demo/stream/{session_id}") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("event:"):
                current = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                events.append((current, json.loads(line[5:])))
    return events


def test_demo_streams_reset_steps_and_done(client) -> None:
    session_id = client.post(
        "/viewer/api/demo/start", json={"task_id": "easy", "step_delay_ms": 0, "max_steps": 4}
    ).json()["session_id"]

    events = read_events(client, session_id)

    assert [name for name, _ in events] == ["reset", "step", "step", "step", "step", "done"]
    done = events[-1][1]
    assert done["task_id"] == "easy"
    assert "heuristic" in done["agent_runtime"]
    assert isinstance(done["success"], bool)


def test_finished_session_is_removed(client) -> None:
    session_id = client.post(
        "/viewer/api/demo/start", json={"step_delay_ms": 0, "max_steps": 1}
    ).json()["session_id"]
    read_events(client, session_id)
    assert read_events(client, session_id) == [("error", {"message": "unknown session"})]


def test_unknown_session(client) -> None:
    response = client.post("/viewer/api/demo/stop/nope")
    assert response.status_code == 200
    assert response.json() == {"stopped": False}
    assert read_events(client, "nope") == [("error", {"message": "unknown session"})]


def test_repeated_stop_returns_the_same_body(client) -> None:
    session_id = client.post(
        "/viewer/api/demo/start", json={"step_delay_ms": 0, "max_steps": 1}
    ).json()["session_id"]

    first = client.post(f"/viewer/api/demo/stop/{session_id}")
    second = client.post(f"/viewer/api/demo/stop/{session_id}")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == {"stopped": True}
    assert second.json() == {"stopped": True}


def test_stop_after_the_stream_finished_reports_no_session(client) -> None:
    session_id = client.post(
        "/viewer/api/demo/start", json={"step_delay_ms": 0, "max_steps": 1}
    ).json()["session_id"]
    read_events(client, session_id)

    response = client.post(f"/viewer/api/demo/stop/{session_id}")
    assert response.status_code == 200
    assert response.json() == {"stopped": False}


@pytest.mark.parametrize(
    "payload",
    [{"step_delay_ms": -1}, {"step_delay_ms": 2501}, {"max_steps": 0}, {"max_steps": 101}],
)
def test_start_validates_its_parameters(client, payload) -> None:
    assert client.post("/viewer/api/demo/start", json=payload).status_code == 422


@pytest.mark.parametrize(
    "alias, public_id", [("beta_suppression", "easy"), ("rescue_phase", "medium")]
)
def test_legacy_task_ids_run_the_public_task(client, alias: str, public_id: str) -> None:
    session_id = client.post(
        "/viewer/api/demo/start", json={"task_id": alias, "step_delay_ms": 0, "max_steps": 2}
    ).json()["session_id"]
    assert read_events(client, session_id)[-1][1]["task_id"] == public_id


def test_unknown_task_falls_back_to_the_default_demo_task(client) -> None:
    session_id = client.post(
        "/viewer/api/demo/start", json={"task_id": "bogus", "step_delay_ms": 0, "max_steps": 1}
    ).json()["session_id"]
    assert read_events(client, session_id)[-1][1]["task_id"] == "hard"


# ---------------------------------------------------------------------------
# Connected-stream cleanup (distinct from never-streamed-session expiry)
#
# These tests exercise the `finally` / exit paths of `stream_viewer_demo` once
# a client has actually connected to `/viewer/api/demo/stream/{session_id}`.
# They do NOT cover a separate background expiry task for sessions that are
# created via `/start` and never streamed.
# ---------------------------------------------------------------------------


class _RequestStub:
    def __init__(self, disconnected_after: int | None = None) -> None:
        self._disconnected_after = disconnected_after
        self.calls = 0

    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self._disconnected_after is not None and self.calls > self._disconnected_after


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OPENAI_API_KEY", "API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def test_stream_cleanup_on_client_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    first_yielded = asyncio.Event()
    closed = asyncio.Event()

    async def controlled_stream(_config: DemoConfig):
        try:
            first_yielded.set()
            yield {"type": "reset", "step": 0}
            yield {"type": "step", "step": 1}
            yield {"type": "done", "step": 2}
        finally:
            closed.set()

    monkeypatch.setattr(server_app, "stream_demo_episode", controlled_stream)
    session = server_app._demo_sessions.create(
        DemoConfig(task_id="easy", step_delay_ms=0, max_steps=2)
    )
    request = _RequestStub(disconnected_after=1)

    async def run() -> list[str]:
        chunks: list[str] = []
        response = await server_app.stream_viewer_demo(session.session_id, request)
        async for chunk in response.body_iterator:
            chunks.append(chunk)
        assert session.session_id not in server_app._demo_sessions.sessions
        assert closed.is_set()
        return chunks

    try:
        chunks = asyncio.run(asyncio.wait_for(run(), timeout=2.0))
        assert first_yielded.is_set()
        assert len(chunks) == 1
        assert "event: reset" in chunks[0]
        assert session.events_sent == 1
        assert request.calls == 2
    finally:
        server_app._demo_sessions.remove(session.session_id)


def test_stream_cleanup_when_consumer_task_is_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    closed = asyncio.Event()
    release = asyncio.Event()

    async def controlled_stream(_config: DemoConfig):
        try:
            yield {"type": "reset", "step": 0}
            # Keep the generator suspended inside __anext__ so cancelling the
            # consumer is delivered here, not after the stream has finished.
            await release.wait()
            yield {"type": "step", "step": 1}
        finally:
            closed.set()

    monkeypatch.setattr(server_app, "stream_demo_episode", controlled_stream)
    session = server_app._demo_sessions.create(
        DemoConfig(task_id="easy", step_delay_ms=0, max_steps=2)
    )
    request = _RequestStub()

    async def run() -> None:
        response = await server_app.stream_viewer_demo(session.session_id, request)
        first = asyncio.Event()

        async def consume() -> None:
            async for _ in response.body_iterator:
                first.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(first.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert closed.is_set()
        assert session.session_id not in server_app._demo_sessions.sessions

    try:
        asyncio.run(asyncio.wait_for(run(), timeout=2.0))
    finally:
        server_app._demo_sessions.remove(session.session_id)


def test_stream_cleanup_on_explicit_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    closed = asyncio.Event()

    async def controlled_stream(_config: DemoConfig):
        try:
            yield {"type": "reset", "step": 0}
            yield {"type": "step", "step": 1}
            yield {"type": "done", "step": 2}
        finally:
            closed.set()

    monkeypatch.setattr(server_app, "stream_demo_episode", controlled_stream)
    session = server_app._demo_sessions.create(
        DemoConfig(task_id="easy", step_delay_ms=0, max_steps=2)
    )
    request = _RequestStub()

    async def run() -> list[str]:
        chunks: list[str] = []
        response = await server_app.stream_viewer_demo(session.session_id, request)
        async for chunk in response.body_iterator:
            chunks.append(chunk)
            result = await server_app.stop_viewer_demo(session.session_id)
            assert result == {"stopped": True}
        assert session.session_id not in server_app._demo_sessions.sessions
        assert closed.is_set()
        return chunks

    try:
        chunks = asyncio.run(asyncio.wait_for(run(), timeout=2.0))
        assert len(chunks) == 1
        assert "event: reset" in chunks[0]
        assert session.events_sent == 1
    finally:
        server_app._demo_sessions.remove(session.session_id)


def test_stream_cleanup_on_generator_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    closed = asyncio.Event()

    async def failing_stream(_config: DemoConfig):
        try:
            yield {"type": "reset", "step": 0}
            raise RuntimeError("boom mid-stream")
        finally:
            closed.set()

    monkeypatch.setattr(server_app, "stream_demo_episode", failing_stream)
    session = server_app._demo_sessions.create(
        DemoConfig(task_id="easy", step_delay_ms=0, max_steps=2)
    )
    request = _RequestStub()
    chunks: list[str] = []

    async def run() -> None:
        response = await server_app.stream_viewer_demo(session.session_id, request)
        async for chunk in response.body_iterator:
            chunks.append(chunk)

    try:
        with pytest.raises(RuntimeError, match="boom mid-stream"):
            asyncio.run(asyncio.wait_for(run(), timeout=2.0))
        assert len(chunks) == 1
        assert "event: reset" in chunks[0]
        assert session.events_sent == 1
        assert session.session_id not in server_app._demo_sessions.sessions
        assert closed.is_set()
    finally:
        server_app._demo_sessions.remove(session.session_id)
