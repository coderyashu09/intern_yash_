"""FastAPI application entrypoint with security headers, rate limiting, and OpenAPI docs."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import router as api_v1_router
from backend.core.config import get_settings
from backend.database.seed import ensure_roles, sync_datasets_and_models_from_disk
from backend.database.session import SessionLocal, init_db

_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        ensure_roles(db)
        sync_datasets_and_models_from_disk(db)
    finally:
        db.close()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="AeroTwin Scientific API",
        description="Physics-Informed Neural Networks for Aerodynamic Digital Twin and Fluid Flow Prediction",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token"],
    )

    @app.middleware("http")
    async def security_and_rate_limit_middleware(request: Request, call_next) -> Response:
        req_id = uuid.uuid4().hex[:12]
        client_ip = request.client.host if request.client else "unknown"

        # Sliding-window rate limit (240 requests / 60s per IP)
        now = time.monotonic()
        bucket = _rate_buckets[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= 240:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded", "request_id": req_id},
            )
        bucket.append(now)

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval';"
        )
        return response

    app.include_router(api_v1_router)
    return app


app = create_app()
