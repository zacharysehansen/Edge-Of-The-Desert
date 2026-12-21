"""HTTP API and static file server for the scenarios page.

    GET  /api/scenarios      the scenarios, their families and the climate dial
    POST /api/scenarios/run  run a combination against business as usual

``run`` returns the eight outputs for 2026 to 2100 against business as usual
under the same climate runs, with the lines, bands and headlines of the stored
ensemble (engine.ensemble, ticket 19) when the store exists.

    python -m engine.server          # default :8765
    python -m engine.server --port 9000
    python -m engine.server --osc-port 9000   # also send each run over OSC
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from aiohttp import web

from engine import ensemble, groundwater, scenarios

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


def _json(data: Any, status: int = 200) -> web.Response:
    return web.json_response(data, status=status)


async def api_scenarios(request: web.Request) -> web.Response:
    """GET /api/scenarios: what the scenarios page offers."""
    return _json({
        "scenarios": scenarios.scenario_list(),
        "families": scenarios.FAMILIES,
        "climate_futures": list(scenarios.CLIMATE_FUTURES),
        "megadrought": [False, True],
    })


OSC = None  # engine.osc.OscEmitter when the server is started with --osc-port


async def api_scenarios_run(request: web.Request) -> web.Response:
    """POST /api/scenarios/run.

    Body: { codes: ["P-1"], climate_future: "middle", megadrought: false }
    """
    body = await request.json() if request.content_length else {}
    try:
        codes = list(body.get("codes", []))
        scenarios.check_combination(codes)
        climate = body.get("climate_future", "middle")
        if climate not in scenarios.CLIMATE_FUTURES:
            raise ValueError(f"climate_future must be one of {', '.join(scenarios.CLIMATE_FUTURES)}")
        drought = body.get("megadrought", False)
        if not isinstance(drought, bool):
            raise ValueError("megadrought must be true or false")
    except ValueError as exc:
        return _json({"error": str(exc)}, status=400)
    result = ensemble.result(codes, climate, drought)
    if OSC is not None:
        for tick in groundwater.ticks(result):
            OSC.send_tick(tick)
    return _json(result)


@web.middleware
async def cors_middleware(request: web.Request, handler):
    resp = web.Response() if request.method == "OPTIONS" else await handler(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


def create_app() -> web.Application:
    app = web.Application(middlewares=[cors_middleware])
    app.router.add_get("/api/scenarios", api_scenarios)
    app.router.add_post("/api/scenarios/run", api_scenarios_run)
    app.router.add_static("/", ROOT, show_index=True)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Edge of the Desert scenario server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--osc-host", default="127.0.0.1")
    ap.add_argument("--osc-port", type=int, default=None,
                    help="send every run's outputs year by year over OSC to this port")
    args = ap.parse_args()
    if args.osc_port:
        global OSC
        from engine.osc import OscEmitter
        OSC = OscEmitter(args.osc_host, args.osc_port)
    logging.basicConfig(level=logging.INFO)
    log.info("Starting server on %s:%d", args.host, args.port)
    web.run_app(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
