"""The display, on this computer only: python -m models.serve, then open http://127.0.0.1:8000

The page asks for /api/today and /api/choices once, and for /api/cell?population=P-1&river=72 each time a choice changes.
"""

from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from models.build import DEFAULT_PATH
from models.lookup import LookupFailed, Results, find

FRONTEND = Path(__file__).parent.parent / "frontend"
PAGES = {"/": ("display.html", "text/html"), "/display.css": ("display.css", "text/css"),
         "/display.js": ("display.js", "text/javascript")}
FONTS = ("Poppins-Bold.woff2", "Poppins-SemiBold.woff2", "Lato-Regular.woff2", "Lato-Bold.woff2")


def server(path: Path = DEFAULT_PATH, port: int = 8000) -> ThreadingHTTPServer:
    with Results(path) as results:  # stop now, and not at the first press, if the database is missing or old
        results.today()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path.startswith("/api/"):
                self._api(url.path, dict(parse_qsl(url.query)))
            elif url.path in PAGES:
                name, kind = PAGES[url.path]
                self._send(HTTPStatus.OK, (FRONTEND / name).read_bytes(), f"{kind}; charset=utf-8")
            elif url.path.removeprefix("/fonts/") in FONTS and (FRONTEND / url.path[1:]).is_file():
                self._send(HTTPStatus.OK, (FRONTEND / url.path[1:]).read_bytes(), "font/woff2")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def _api(self, name: str, asked: dict[str, str]) -> None:
            try:
                with Results(path) as results:
                    if name == "/api/today":
                        found: dict = results.today()
                    elif name == "/api/choices":
                        found = results.choices()
                    elif name == "/api/cell":
                        found = results.cell(find(asked))
                    else:
                        raise LookupFailed("no such page")
            except LookupFailed as error:
                self._send(HTTPStatus.NOT_FOUND, json.dumps({"error": str(error)}).encode(), "application/json")
                return
            self._send(HTTPStatus.OK, json.dumps(found).encode(), "application/json")

        def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    try:
        display = server(port=int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    except (LookupFailed, OSError) as error:
        sys.exit(f"The display cannot start: {error}")
    print(f"Open http://127.0.0.1:{display.server_port}  (Ctrl+C stops it)")
    try:
        display.serve_forever()
    except KeyboardInterrupt:
        pass
