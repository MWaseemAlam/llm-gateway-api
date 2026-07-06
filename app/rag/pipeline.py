from __future__ import annotations

from app.llm.gateway import LLMGateway
from app.models.schemas import ChatMessage, RetrievedChunk, Role, TokenUsage
from app.rag.vector_store import VectorStore

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "context provided below. If the answer isn't in the context, say you "
    "don't have enough information rather than guessing.\n\nContext:\n{context}"
)


async def answer_with_context(
    query: str,
    store: VectorStore,
    gateway: LLMGateway,
    top_k: int = 4,
) -> tuple[str, list[RetrievedChunk], TokenUsage]:
    results = store.search(query, top_k=top_k)

    sources = [
        RetrievedChunk(
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            score=round(score, 4),
        )
        for chunk, score in results
    ]

    context = "\n\n---\n\n".join(s.text for s in sources) or "No relevant context found."

    messages = [
        ChatMessage(role=Role.system, content=RAG_SYSTEM_PROMPT.format(context=context)),
        ChatMessage(role=Role.user, content=query),
    ]

    result, provider_used, _ = await gateway.complete(messages=messages, max_tokens=1024)
    provider = gateway.get_provider(provider_used)

    usage = TokenUsage(
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        total_tokens=result.input_tokens + result.output_tokens,
        estimated_cost_usd=provider.estimate_cost(result.input_tokens, result.output_tokens),
    )

    return result.content, sources, usage
