"""HTTP + WebSocket API for the installation — PHASE4.md §6.

Provides the real-time session interface over aiohttp:

    POST   /session           → create a new session
    GET    /session/:id       → session status
    POST   /session/:id/tick  → advance one year (or use the running clock)
    POST   /session/:id/place → place a token
    POST   /session/:id/remove → remove a token
    POST   /session/:id/start → start the running clock
    POST   /session/:id/pause → pause the clock
    POST   /session/:id/scrub → peek forward (paused only)
    POST   /session/:id/reset → reset to initial condition
    DELETE /session/:id       → destroy session
    PATCH  /session/:id/clock → set clock rate

    WS     /session/:id/ws    → real-time tick stream

Usage::

    python -m engine.server          # default :8765
    python -m engine.server --port 9000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web

from engine.session import Session
from engine.simulate import Engine
from engine.wui import wui_exposure

log = logging.getLogger(__name__)

_sessions: dict[str, Session] = {}
_ws_clients: dict[str, set[web.WebSocketResponse]] = {}
_clock_tasks: dict[str, asyncio.Task] = {}


def _json(data: Any, status: int = 200) -> web.Response:
    return web.json_response(data, status=status)


def _get_session(request: web.Request) -> tuple[str, Session]:
    sid = request.match_info["sid"]
    session = _sessions.get(sid)
    if session is None:
        raise web.HTTPNotFound(text=json.dumps({"error": "session not found"}),
                               content_type="application/json")
    return sid, session


# ── session lifecycle ──────────────────────────────────────────────────────

async def create_session(request: web.Request) -> web.Response:
    body = await request.json() if request.content_length else {}
    sid = str(uuid.uuid4())[:8]
    session = Session(
        tier=body.get("tier", "local"),
        climate_future=body.get("climate_future", "hold"),
        seed=body.get("seed", 42),
        clock_rate=body.get("clock_rate", 1.0),
        osc_host=body.get("osc_host"),
        osc_port=body.get("osc_port", 9000),
        osc_prefix=body.get("osc_prefix", "/eotd"),
    )
    _sessions[sid] = session
    _ws_clients[sid] = set()
    return _json({"id": sid, **session.status()}, status=201)


async def get_session(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    return _json({"id": sid, **session.status()})


async def destroy_session(request: web.Request) -> web.Response:
    sid, _ = _get_session(request)
    _stop_clock(sid)
    for ws in list(_ws_clients.get(sid, [])):
        await ws.close()
    _ws_clients.pop(sid, None)
    del _sessions[sid]
    return _json({"destroyed": sid})


# ── tick / tokens / clock ──────────────────────────────────────────────────

async def tick(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    outputs = session.tick()
    await _broadcast(sid, outputs)
    return _json(outputs)


async def place_token(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    body = await request.json()
    summary = session.place(body["token_type"], body["parcel_id"])
    return _json(summary)


async def remove_token(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    body = await request.json()
    summary = session.remove(body["token_type"], body["parcel_id"])
    return _json(summary)


async def start_clock(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    session.start()
    _start_clock(sid)
    return _json(session.status())


async def pause_clock(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    session.pause()
    _stop_clock(sid)
    return _json(session.status())


async def set_clock_rate(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    body = await request.json()
    session.set_clock_rate(body["clock_rate"])
    return _json(session.status())


async def scrub(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    if not session.paused:
        return _json({"error": "pause the session before scrubbing"}, status=400)
    body = await request.json() if request.content_length else {}
    horizon = body.get("horizon_years", 20)
    trajectory = session.scrub(horizon)
    return _json({"horizon_years": horizon, "trajectory": trajectory})


async def get_wui(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    return _json(wui_exposure(session.token_set))


async def reset_session(request: web.Request) -> web.Response:
    sid, session = _get_session(request)
    _stop_clock(sid)
    status = session.reset()
    return _json({"id": sid, **status})


# ── running clock ──────────────────────────────────────────────────────────

def _start_clock(sid: str) -> None:
    _stop_clock(sid)
    _clock_tasks[sid] = asyncio.ensure_future(_clock_loop(sid))


def _stop_clock(sid: str) -> None:
    task = _clock_tasks.pop(sid, None)
    if task and not task.done():
        task.cancel()


async def _clock_loop(sid: str) -> None:
    """Tick at the session's clock rate until paused or destroyed."""
    while True:
        session = _sessions.get(sid)
        if session is None or session.paused:
            break
        interval = 1.0 / session.clock_rate
        await asyncio.sleep(interval)
        session = _sessions.get(sid)
        if session is None or session.paused:
            break
        outputs = session.tick()
        await _broadcast(sid, outputs)


# ── WebSocket ──────────────────────────────────────────────────────────────

async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    sid, session = _get_session(request)
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    _ws_clients.setdefault(sid, set()).add(ws)
    await ws.send_json({"type": "connected", **session.status()})

    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                data = json.loads(msg.data)
                cmd = data.get("cmd")
                resp = await _handle_ws_cmd(sid, session, cmd, data)
                await ws.send_json(resp)
    finally:
        _ws_clients.get(sid, set()).discard(ws)

    return ws


async def _handle_ws_cmd(
    sid: str, session: Session, cmd: str | None, data: dict,
) -> dict:
    if cmd == "tick":
        outputs = session.tick()
        await _broadcast(sid, outputs, exclude_sender=False)
        return {"type": "tick", **outputs}
    if cmd == "place":
        summary = session.place(data["token_type"], data["parcel_id"])
        return {"type": "place", **summary}
    if cmd == "remove":
        summary = session.remove(data["token_type"], data["parcel_id"])
        return {"type": "remove", **summary}
    if cmd == "start":
        session.start()
        _start_clock(sid)
        return {"type": "started", **session.status()}
    if cmd == "pause":
        session.pause()
        _stop_clock(sid)
        return {"type": "paused", **session.status()}
    if cmd == "reset":
        _stop_clock(sid)
        return {"type": "reset", **session.reset()}
    if cmd == "status":
        return {"type": "status", **session.status()}
    if cmd == "clock_rate":
        session.set_clock_rate(data.get("clock_rate", 1.0))
        return {"type": "clock_rate", **session.status()}
    return {"type": "error", "message": f"unknown command: {cmd}"}


async def _broadcast(
    sid: str,
    outputs: dict,
    exclude_sender: bool = False,
) -> None:
    clients = _ws_clients.get(sid, set())
    msg = json.dumps({"type": "tick", **outputs})
    stale = []
    for ws in clients:
        if ws.closed:
            stale.append(ws)
            continue
        try:
            await ws.send_str(msg)
        except Exception:
            stale.append(ws)
    for ws in stale:
        clients.discard(ws)


# ── stateless simulate API (for the Phase 3 slider frontend) ───────────────

_engine_cache: dict[str, Engine] = {}


def _get_engine(tier: str = "regional") -> Engine:
    if tier not in _engine_cache:
        _engine_cache[tier] = Engine(tier=tier)
    return _engine_cache[tier]


async def api_simulate(request: web.Request) -> web.Response:
    """POST /api/simulate — wraps Engine.simulate() for the frontend.

    Body: { deltas: {}, month: 7, duration_months: 12, tier: "regional" }
    Returns the §8 output contract per model.
    """
    body = await request.json() if request.content_length else {}
    tier = body.get("tier", "regional")
    eng = _get_engine(tier)
    result = eng.simulate(
        deltas=body.get("deltas", {}),
        month=body.get("month", 7),
        duration_months=body.get("duration_months", 12),
    )
    return _json(result)


async def api_scenarios(request: web.Request) -> web.Response:
    """GET /api/scenarios — the scenario tokens the scenarios page offers."""
    from engine import scenarios
    return _json({"scenarios": scenarios.scenario_list(),
                  "climate_futures": list(scenarios.CLIMATE_FUTURES)})


async def api_scenarios_run(request: web.Request) -> web.Response:
    """POST /api/scenarios/run — run scenario tokens against business-as-usual.

    Body: { codes: ["P-1"], climate_future: "hold", ensemble_n: 0 }
    """
    from engine import scenarios
    body = await request.json() if request.content_length else {}
    try:
        result = scenarios.run(
            list(body.get("codes", [])),
            climate_future=body.get("climate_future", "hold"),
            ensemble_n=int(body.get("ensemble_n", 0)),
        )
    except ValueError as exc:
        return _json({"error": str(exc)}, status=400)
    return _json(result)


async def api_baseline(request: web.Request) -> web.Response:
    """POST /api/baseline — default-scenario output for calibrating the UI baseline."""
    body = await request.json() if request.content_length else {}
    tier = body.get("tier", "regional")
    month = body.get("month", 7)
    duration_months = body.get("duration_months", 12)
    eng = _get_engine(tier)
    result = eng.simulate(deltas={}, month=month, duration_months=duration_months)
    return _json(result)


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        resp = web.Response()
    else:
        resp = await handler(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


# ── app factory ────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]


def create_app() -> web.Application:
    app = web.Application(middlewares=[cors_middleware])

    # Stateless simulate API (Phase 3 frontend)
    app.router.add_post("/api/simulate", api_simulate)
    app.router.add_post("/api/baseline", api_baseline)

    # Scenario tokens (scenarios page)
    app.router.add_get("/api/scenarios", api_scenarios)
    app.router.add_post("/api/scenarios/run", api_scenarios_run)

    # Session API (Phase 4 installation)
    app.router.add_post("/session", create_session)
    app.router.add_get("/session/{sid}", get_session)
    app.router.add_delete("/session/{sid}", destroy_session)
    app.router.add_post("/session/{sid}/tick", tick)
    app.router.add_post("/session/{sid}/place", place_token)
    app.router.add_post("/session/{sid}/remove", remove_token)
    app.router.add_post("/session/{sid}/start", start_clock)
    app.router.add_post("/session/{sid}/pause", pause_clock)
    app.router.add_patch("/session/{sid}/clock", set_clock_rate)
    app.router.add_post("/session/{sid}/scrub", scrub)
    app.router.add_post("/session/{sid}/reset", reset_session)
    app.router.add_get("/session/{sid}/wui", get_wui)
    app.router.add_get("/session/{sid}/ws", ws_handler)

    # Static files — serve the repo root so /frontend/ and /model/ are siblings
    app.router.add_static("/", ROOT, show_index=True)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Edge of the Desert session server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    log.info("Starting server on %s:%d", args.host, args.port)
    web.run_app(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
