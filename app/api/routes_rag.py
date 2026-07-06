from __future__ import annotations

from fastapi import APIRouter, Depends, UploadFile

from app.core.dependencies import get_current_user_id
from app.llm.gateway import LLMGateway, get_gateway
from app.middleware.token_tracking import UsageTracker, get_usage_tracker
from app.models.schemas import DocumentUploadResponse, RAGQueryRequest, RAGQueryResponse
from app.rag.chunking import chunk_text
from app.rag.pipeline import answer_with_context
from app.rag.vector_store import VectorStore, get_vector_store, new_document_id

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/documents", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile,
    user_id: str = Depends(get_current_user_id),
    store: VectorStore = Depends(get_vector_store),
) -> DocumentUploadResponse:
    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8", errors="ignore")

    chunks = chunk_text(text)
    document_id = new_document_id()
    created = store.upsert(document_id, chunks)

    return DocumentUploadResponse(
        document_id=document_id,
        chunks_created=created,
        status="indexed",
    )


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    user_id: str = Depends(get_current_user_id),
    store: VectorStore = Depends(get_vector_store),
) -> dict:
    deleted = store.delete_document(document_id)
    return {"document_id": document_id, "chunks_deleted": deleted}


@router.post("/query", response_model=RAGQueryResponse)
async def query_documents(
    request: RAGQueryRequest,
    user_id: str = Depends(get_current_user_id),
    store: VectorStore = Depends(get_vector_store),
    gateway: LLMGateway = Depends(get_gateway),
    tracker: UsageTracker = Depends(get_usage_tracker),
) -> RAGQueryResponse:
    tracker.check_budget(user_id)

    answer, sources, usage = await answer_with_context(
        query=request.query, store=store, gateway=gateway, top_k=request.top_k
    )
    tracker.record(user_id, usage.total_tokens)

    return RAGQueryResponse(answer=answer, sources=sources, usage=usage)
