"""HTTP Request-ID propagation and timing middleware."""

from __future__ import annotations

import re
import time
from uuid import uuid4

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.logging import get_logger, request_id_ctx

logger = get_logger(__name__)

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,36}$")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign or validate bounded X-Request-ID and record structured request latency."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        incoming_id = request.headers.get("X-Request-ID")
        candidate = incoming_id.strip() if incoming_id else ""
        if candidate and _SAFE_REQUEST_ID_RE.fullmatch(candidate):
            req_id = candidate
        else:
            req_id = str(uuid4())
            if candidate:
                logger.warning(
                    "Rejected invalid or oversized X-Request-ID header; assigned generated UUID",
                    extra={"incoming_length": len(candidate)},
                )
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "HTTP request completed",
                extra={
                    "method": request.method,
                    "path": str(request.url.path),
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)
