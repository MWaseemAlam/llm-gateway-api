from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Role(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"


class ChatMessage(BaseModel):
    role: Role
    content: str = Field(..., min_length=1, max_length=32_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str | None = Field(default=None, description="Optional explicit model override")
    stream: bool = False
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    @field_validator("messages")
    @classmethod
    def must_have_at_least_one_user_message(cls, v: list[ChatMessage]) -> list[ChatMessage]:
        if not any(m.role == Role.user for m in v):
            raise ValueError("messages must include at least one user message")
        return v


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class ChatResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    content: str
    provider_used: str
    model_used: str
    usage: TokenUsage
    latency_ms: int


class DocumentUploadResponse(BaseModel):
    document_id: str
    chunks_created: int
    status: str


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    stream: bool = False


class RetrievedChunk(BaseModel):
    document_id: str
    chunk_index: int
    text: str
    score: float


class RAGQueryResponse(BaseModel):
    answer: str
    sources: list[RetrievedChunk]
    usage: TokenUsage


# --- Example of forcing structured output from the LLM itself ---
class ExtractedEntities(BaseModel):
    """Schema we force the LLM to fill via prompted structured output + validation/retry."""

    people: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    summary: str = Field(..., max_length=500)


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


class JobRecord(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    result: dict[str, Any] | None = None
    error: str | None = None
