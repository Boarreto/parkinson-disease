# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
FastAPI application for the Parkinsons Motor Environment.

This module creates an HTTP server that exposes the ParkinsonsMotorEnvironment
over HTTP and WebSocket endpoints, compatible with EnvClient.

Endpoints:
    - POST /reset: Reset the environment
    - POST /step: Execute an action
    - GET /state: Get current environment state
    - GET /schema: Get action/observation schemas
    - WS /ws: WebSocket endpoint for persistent sessions

Usage:
    # Development (with auto-reload):
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

    # Production:
    uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 4

    # Or run directly:
    python -m server.app
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from core.models import ParkinsonsMotorAction, ParkinsonsMotorObservation
    from demo.agent_runner import DemoConfig, stream_demo_episode
    from demo.session_manager import DemoSessionManager
    from server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment
except ImportError:
    from parkinsons_Motor.core.models import ParkinsonsMotorAction, ParkinsonsMotorObservation
    from parkinsons_Motor.demo.agent_runner import DemoConfig, stream_demo_episode
    from parkinsons_Motor.demo.session_manager import DemoSessionManager
    from parkinsons_Motor.server.parkinsons_Motor_environment import (
        ParkinsonsMotorEnvironment,
    )


# Create the app with web interface and README integration
app = create_app(
    ParkinsonsMotorEnvironment,
    ParkinsonsMotorAction,
    ParkinsonsMotorObservation,
    env_name="parkinsons_Motor",
    max_concurrent_envs=32,  # increase this number to allow more concurrent WebSocket sessions
)

# Mount static assets and expose MyoSuite demo at /viewer. The pip package leaves the viewer
# out, so the API still starts without it.
_static_dir = Path(__file__).parent.parent / "static"
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


_viewer_html_path = _static_dir / "myosuite_demo" / "index.html"
_viewer_bundle_path = _static_dir / "myosuite_demo" / "dist" / "mujoco_wasm.js"
_demo_sessions = DemoSessionManager()

_log = logging.getLogger("parkinsons_Motor.server")


@app.middleware("http")
async def redirect_legacy_space_routes(request: Request, call_next):
    if request.url.path in {"", "/", "/web"}:
        return RedirectResponse(url="/viewer", status_code=307)
    return await call_next(request)


async def _prewarm_calibration() -> None:
    """Move the one-time calibration I/O off the user's first /reset.

    `calibrate()` is `lru_cache`d, so the cost is paid exactly once per
    process. Doing it here means the cost lands during Docker cold-start
    (which is already slow and unattributed) instead of inside the first
    `/reset` request after a wake — making the first user interaction
    feel snappy. Failures are non-fatal: the env will still self-heal
    on first call.
    """

    def _warm() -> None:
        try:
            try:
                from parkinsons_Motor.core.calibration import calibrate  # type: ignore
            except ImportError:
                from core.calibration import calibrate  # type: ignore
            calibrate()
        except Exception as exc:  # pragma: no cover - best effort
            _log.warning("calibration prewarm failed (will lazy-load on first reset): %s", exc)

    await asyncio.to_thread(_warm)


# `create_app()` builds the FastAPI app, so wrap its lifespan rather than passing our own
# to the constructor. The deprecated `@app.on_event("startup")` did the same job.
_create_app_lifespan = app.router.lifespan_context


@asynccontextmanager
async def _lifespan(app_: Any) -> AsyncIterator[Any]:
    async with _create_app_lifespan(app_) as state:
        await _prewarm_calibration()
        yield state


app.router.lifespan_context = _lifespan


class ViewerDemoStartRequest(BaseModel):
    task_id: str = Field(default="easy")
    agent_type: str = Field(default="auto")
    step_delay_ms: int = Field(default=450, ge=0, le=2500)
    max_steps: int | None = Field(default=None, ge=1, le=100)


@app.post("/viewer/api/demo/start")
async def start_viewer_demo(payload: ViewerDemoStartRequest):
    session = _demo_sessions.create(
        DemoConfig(
            task_id=payload.task_id,
            agent_type=payload.agent_type,
            step_delay_ms=payload.step_delay_ms,
            max_steps=payload.max_steps,
        )
    )
    return {"session_id": session.session_id}


@app.post("/viewer/api/demo/stop/{session_id}")
async def stop_viewer_demo(session_id: str):
    return {"stopped": _demo_sessions.stop(session_id)}


@app.get("/viewer/api/demo/stream/{session_id}")
async def stream_viewer_demo(session_id: str, request: Request):
    session = _demo_sessions.get(session_id)
    if session is None:

        async def missing():
            yield 'event: error\ndata: {"message":"unknown session"}\n\n'

        return StreamingResponse(missing(), media_type="text/event-stream")

    async def events():
        try:
            async with aclosing(stream_demo_episode(session.config)) as stream:
                async for event in stream:
                    if session.stopped or await request.is_disconnected():
                        break
                    session.events_sent += 1
                    yield f"event: {event.get('type', 'step')}\ndata: {json.dumps(event)}\n\n"
                    await asyncio.sleep(0)
        finally:
            _demo_sessions.remove(session_id)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/viewer", response_class=HTMLResponse)
async def viewer():
    if not _viewer_bundle_path.exists():
        return HTMLResponse(
            content="""
<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>Viewer Build Required</title>
    <style>
      body {
        font-family: Arial, sans-serif;
        margin: 0;
        min-height: 100vh;
        display: grid;
        place-items: center;
        background: #f4f6f8;
        color: #1f2933;
      }
      main {
        max-width: 720px;
        padding: 32px;
        background: white;
        border: 1px solid #d9e2ec;
        border-radius: 12px;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
      }
      code {
        background: #eef2f6;
        padding: 2px 6px;
        border-radius: 4px;
      }
      pre {
        background: #111827;
        color: #f9fafb;
        padding: 16px;
        border-radius: 8px;
        overflow-x: auto;
      }
    </style>
  </head>
  <body>
    <main>
      <h1>Viewer frontend is not built</h1>
      <p>
        The API server is running, but the optional MyoSuite viewer needs a generated
        <code>static/myosuite_demo/dist/mujoco_wasm.js</code> bundle that is not present in this checkout.
      </p>
      <p>Build the frontend assets inside <code>static/myosuite_demo</code>, then reload this page.</p>
      <pre>cd static/myosuite_demo
build_windows.bat</pre>
    </main>
  </body>
</html>
""",
            status_code=503,
        )
    html = _viewer_html_path.read_text(encoding="utf-8")
    # Inject base tag so all relative paths resolve against the static mount
    html = html.replace(
        "<head>",
        '<head>\n        <base href="/static/myosuite_demo/">',
        1,
    )
    return HTMLResponse(content=html)


def main(host: str = "0.0.0.0", port: int = 8000):
    """
    Entry point for direct execution via uv run or python -m.

    This function enables running the server without Docker:
        uv run --project . server
        uv run --project . server --port 8001
        python -m parkinsons_Motor.server.app

    Args:
        host: Host address to bind to (default: "0.0.0.0")
        port: Port number to listen on (default: 8000)

    For production deployments, consider using uvicorn directly with
    multiple workers:
        uvicorn parkinsons_Motor.server.app:app --workers 4
    """
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.host == "0.0.0.0" and args.port == 8000:
        main()
    else:
        main(host=args.host, port=args.port)
