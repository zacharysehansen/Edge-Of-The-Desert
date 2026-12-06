"""HTTP API and static file server for the scenarios page.

    GET  /api/scenarios      the scenarios, their families and the climate dial
    POST /api/scenarios/run  run a combination against business as usual

The annual water budget is not built yet, so ``run`` checks the request and
answers 501. The page and the API shape are kept from v4 so that the front
end does not change when the engine arrives.

    python -m engine.server          # default :8765
    python -m engine.server --port 9000
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from aiohttp import web

from engine import scenarios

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


async def api_scenarios_run(request: web.Request) -> web.Response:
    """POST /api/scenarios/run.

    Body: { codes: ["P-1"], climate_future: "middle", megadrought: false }
    """
    body = await request.json() if request.content_length else {}
    try:
        scenarios.check_combination(list(body.get("codes", [])))
        climate = body.get("climate_future", "middle")
        if climate not in scenarios.CLIMATE_FUTURES:
            raise ValueError(f"climate_future must be one of {', '.join(scenarios.CLIMATE_FUTURES)}")
    except ValueError as exc:
        return _json({"error": str(exc)}, status=400)
    return _json({"error": "the annual water budget engine is not built yet"}, status=501)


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
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    log.info("Starting server on %s:%d", args.host, args.port)
    web.run_app(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
