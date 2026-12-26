"""Protections for running this server as a public demo: per-visitor and daily
limits on Claude calls, a request-size cap, CORS and embed headers.

Off by default, so local development behaves exactly as before. Everything is
set with environment variables (see .env.example):

    DEMO_MODE               unset | mock | live
                              unset: no limits, Claude is called whenever a key is set
                              mock:  never call Claude, every answer is the mock
                              live:  call Claude, within the limits below
    DEMO_RATE_LIMIT         Claude calls per visitor per window   (default: 15)
    DEMO_RATE_WINDOW        window length in seconds              (default: 3600)
    DEMO_DAILY_CAP          Claude calls per day, all visitors    (default: 300)
    DEMO_MAX_BODY_BYTES     largest accepted POST body            (default: 64 KiB)
    DEMO_MAX_MESSAGE_CHARS  longest chat question                 (default: 2000)
    DEMO_ALLOWED_ORIGINS    comma-separated frontend origins      (default: *)
    DEMO_FRAME_ANCESTORS    who may embed the app in an iframe
    DEMO_PROXY_HOPS         proxies that append to X-Forwarded-For (default: 1)

A visitor over the limit isn't refused: the endpoint answers with the same
mock fallback it uses when ANTHROPIC_API_KEY is unset, which the frontend
already labels as "not retrieved". The free in-memory endpoints (/search,
/parcel-detail, /model-info) are never limited.

Limits live in memory, so they reset on restart and are per ECS task. That's
fine for one small task; pair it with a monthly spend limit on the API key.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, Response


def _env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


DEMO_MODE = os.getenv("DEMO_MODE", "").strip().lower()
RATE_LIMIT = int(os.getenv("DEMO_RATE_LIMIT", "15"))
RATE_WINDOW = int(os.getenv("DEMO_RATE_WINDOW", "3600"))
DAILY_CAP = int(os.getenv("DEMO_DAILY_CAP", "300"))
MAX_BODY_BYTES = int(os.getenv("DEMO_MAX_BODY_BYTES", str(64 * 1024)))
MAX_MESSAGE_CHARS = int(os.getenv("DEMO_MAX_MESSAGE_CHARS", "2000"))
ALLOWED_ORIGINS = _env_list("DEMO_ALLOWED_ORIGINS", "*")
FRAME_ANCESTORS = os.getenv(
    "DEMO_FRAME_ANCESTORS", "'self' https://dominic-vicente.com https://www.dominic-vicente.com"
)
# Each proxy appends the address it received the request from, so the client
# is the Nth entry from the right. Production is CloudFront -> ALB, so 2 there;
# 1 for the ALB alone. Earlier entries are client-supplied and can't be trusted.
# 0 takes the leftmost entry instead: for hosts with an unknown proxy chain
# (Hugging Face Spaces), where a wrong count would put every visitor in one
# bucket. A client can forge that entry, but the daily cap still holds.
PROXY_HOPS = int(os.getenv("DEMO_PROXY_HOPS", "1"))

if DEMO_MODE not in {"", "mock", "live"}:
    raise RuntimeError(f"DEMO_MODE must be unset, 'mock' or 'live', not {DEMO_MODE!r}")


class _Limiter:
    """Sliding-window limit per visitor plus a global daily cap."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._day = time.strftime("%Y-%m-%d")
        self._today = 0
        self._lock = threading.Lock()

    def take(self, visitor: str) -> bool:
        now = time.time()
        with self._lock:
            day = time.strftime("%Y-%m-%d")
            if day != self._day:
                # A new day: also drop visitors with no recent hits, so the
                # dict doesn't grow with every address ever seen.
                self._day, self._today = day, 0
                self._hits = defaultdict(
                    deque, {v: h for v, h in self._hits.items() if h and now - h[-1] <= RATE_WINDOW}
                )
            hits = self._hits[visitor]
            while hits and now - hits[0] > RATE_WINDOW:
                hits.popleft()
            if len(hits) >= RATE_LIMIT or self._today >= DAILY_CAP:
                return False
            hits.append(now)
            self._today += 1
            return True


_limiter = _Limiter()


def visitor_of(conn: HTTPConnection) -> str:
    """Client address for a request or websocket, as seen past our own proxies."""
    forwarded = [h.strip() for h in conn.headers.get("x-forwarded-for", "").split(",") if h.strip()]
    if forwarded and PROXY_HOPS == 0:
        return forwarded[0]
    if forwarded and len(forwarded) >= PROXY_HOPS:
        return forwarded[-PROXY_HOPS]
    return conn.client.host if conn.client else "unknown"


def origin_allowed(conn: HTTPConnection) -> bool:
    """CORS doesn't cover websockets, so /ws/rag/chat checks Origin itself."""
    if "*" in ALLOWED_ORIGINS:
        return True
    return conn.headers.get("origin") in ALLOWED_ORIGINS


def claude_budget(conn: HTTPConnection):
    """A callable for permit_rag that says whether this visitor may make one
    more Claude call, spending from their budget when it says yes. Passed as a
    callable rather than checked up front so a cached answer, or a server with
    no API key, costs the visitor nothing."""
    if DEMO_MODE == "":
        return lambda: True
    if DEMO_MODE == "mock":
        return lambda: False
    visitor = visitor_of(conn)
    return lambda: _limiter.take(visitor)


class _GuardMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
                return JSONResponse({"detail": "Request body too large."}, status_code=413)

        response = await call_next(request)
        response.headers["Content-Security-Policy"] = f"frame-ancestors {FRAME_ANCESTORS}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response


def install_demo_guard(app: FastAPI) -> None:
    """Adds CORS and the guard middleware. Claude-call limits are applied per
    endpoint through claude_budget, since the websocket bypasses middleware."""
    app.add_middleware(_GuardMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
