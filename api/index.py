"""Vercel ASGI entrypoint with safe startup diagnostics."""

from __future__ import annotations

import traceback

try:
    from app.main import app
except Exception as exc:  # noqa: BLE001
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    _err_msg = f"{type(exc).__name__}: {exc}"
    _err_trace = traceback.format_exc()
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    async def startup_error(path: str = ""):
        return JSONResponse(
            status_code=500,
            content={
                "error": "Startup import failed",
                "detail": _err_msg,
                "traceback": _err_trace,
            },
        )

__all__ = ["app"]
