from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Deque, Dict

from fastapi import HTTPException, Request

from app.core.config import get_settings

# Simple in-memory token bucket (single-process).
_hits: Dict[str, Deque[float]] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    settings = get_settings()
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    window = 60.0
    q = _hits[ip]

    while q and (now - q[0]) > window:
        q.popleft()

    if len(q) >= settings.rate_limit_per_minute:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    q.append(now)

