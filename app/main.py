from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import routes_chat, routes_jobs, routes_rag
from app.config import get_settings
from app.llm.base import ProviderError

logging.basicConfig(level=logging.INFO)

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description=(
        "Provider-agnostic LLM gateway with automatic fallback, streaming, "
        "RAG, structured-output extraction, and async job handling."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_chat.router)
app.include_router(routes_rag.router)
app.include_router(routes_jobs.router)


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content={"detail": f"LLM provider error: {exc}"},
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "environment": settings.environment}
