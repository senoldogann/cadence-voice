"""Serve the demo page and mint short-lived LiveKit tokens. For local development only.

Run from the repository root:  ``uv run python examples/web-client/token_server.py``
It binds to 127.0.0.1 and has no authentication: do not expose it to a network.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from dotenv import load_dotenv
from livekit import api

HERE = Path(__file__).resolve().parent
TOKEN_TTL = timedelta(minutes=15)


def make_token(environ: dict[str, str] | os._Environ[str]) -> dict[str, str]:
    """A fresh room and a token that may only join that room."""
    room = f"cadence-{uuid.uuid4().hex[:8]}"
    token = (
        api.AccessToken(environ["LIVEKIT_API_KEY"], environ["LIVEKIT_API_SECRET"])
        .with_identity(f"user-{uuid.uuid4().hex[:6]}")
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .with_ttl(TOKEN_TTL)
        .to_jwt()
    )
    return {"url": environ["LIVEKIT_URL"], "token": token, "room": room}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/api/token":
            self._send(200, "application/json", json.dumps(make_token(os.environ)).encode())
        elif self.path in {"/", "/index.html"}:
            self._send(200, "text/html; charset=utf-8", (HERE / "index.html").read_bytes())
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    load_dotenv(".env")
    missing = [
        k for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET") if not os.environ.get(k)
    ]
    if missing:
        print(
            f"missing environment variables: {', '.join(missing)} (see .env.example)",
            file=sys.stderr,
        )
        return 2
    print("demo page: http://127.0.0.1:8080")
    HTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
