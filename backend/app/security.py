from __future__ import annotations

"""Security helpers for the public-read / protected-trigger API pattern."""

import os
import time
from collections import defaultdict

from dotenv import load_dotenv
from fastapi import Header, HTTPException, Request

load_dotenv()

REFRESH_API_KEY = os.getenv("REFRESH_API_KEY", "dev-only-change-me")
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 5

_request_log: dict[str, list[float]] = defaultdict(list)


def require_refresh_key(x_api_key: str = Header(default="")) -> None:
    if not x_api_key or x_api_key != REFRESH_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


def rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS
    _request_log[ip] = [timestamp for timestamp in _request_log[ip] if timestamp > window_start]

    if len(_request_log[ip]) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded — max {RATE_LIMIT_MAX_REQUESTS} requests "
                f"per {RATE_LIMIT_WINDOW_SECONDS}s"
            ),
        )
    _request_log[ip].append(now)
