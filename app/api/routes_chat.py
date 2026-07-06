from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.core.dependencies import get_current_user_id
from app.llm.base import ProviderError
from app.llm.gateway import LLMGateway, get_gateway
from app.middleware.token_tracking import UsageTracker, get_usage_tracker
from app.models.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ExtractedEntities,
    Role,
    TokenUsage,
)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/completions", response_model=ChatResponse)
async def chat_completion(
    request: ChatRequest,
    user_id: str = Depends(get_current_user_id),
    gateway: LLMGateway = Depends(get_gateway),
    tracker: UsageTracker = Depends(get_usage_tracker),
) -> ChatResponse:
    tracker.check_budget(user_id)

    result, provider_used, latency_ms = await gateway.complete(
        messages=request.messages,
        model=request.model,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
    )

    provider = gateway.get_provider(provider_used)
    usage = TokenUsage(
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        total_tokens=result.input_tokens + result.output_tokens,
        estimated_cost_usd=provider.estimate_cost(result.input_tokens, result.output_tokens),
    )
    tracker.record(user_id, usage.total_tokens)

    return ChatResponse(
        content=result.content,
        provider_used=provider_used,
        model_used=result.model_used,
        usage=usage,
        latency_ms=latency_ms,
    )


@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    user_id: str = Depends(get_current_user_id),
    gateway: LLMGateway = Depends(get_gateway),
    tracker: UsageTracker = Depends(get_usage_tracker),
) -> StreamingResponse:
    tracker.check_budget(user_id)

    async def event_generator():
        try:
            async for chunk, provider_name in gateway.stream(
                messages=request.messages,
                model=request.model,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            ):
                payload = json.dumps({"delta": chunk, "provider": provider_name})
                yield f"data: {payload}\n\n"
        except ProviderError as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/extract", response_model=ExtractedEntities)
async def extract_entities(
    text: str,
    user_id: str = Depends(get_current_user_id),
    gateway: LLMGateway = Depends(get_gateway),
    max_retries: int = 2,
) -> ExtractedEntities:
    """
    Forces the LLM to return JSON matching ExtractedEntities, validates it
    with Pydantic, and retries with the validation error fed back to the
    model if parsing fails. This "structured output with retry" pattern is
    the production-grade alternative to trusting raw LLM text.
    """
    schema_hint = json.dumps(ExtractedEntities.model_json_schema())
    base_prompt = (
        f"Extract entities from the text below. Respond with ONLY valid JSON "
        f"matching this schema, no prose, no markdown fences.\n\nSchema: {schema_hint}"
        f"\n\nText:\n{text}"
    )

    messages = [ChatMessage(role=Role.user, content=base_prompt)]
    last_error: str = ""

    for attempt in range(max_retries + 1):
        result, _, _ = await gateway.complete(messages=messages, max_tokens=1024, temperature=0.0)
        raw = result.content.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            return ExtractedEntities.model_validate_json(raw)
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            messages.append(ChatMessage(role=Role.assistant, content=result.content))
            messages.append(
                ChatMessage(
                    role=Role.user,
                    content=f"That JSON was invalid: {last_error}. Return corrected JSON only.",
                )
            )

    raise ProviderError(f"Model failed to produce valid structured output: {last_error}")
