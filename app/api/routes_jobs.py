from __future__ import annotations

import asyncio
import uuid
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.core.dependencies import get_current_user_id
from app.llm.gateway import LLMGateway, get_gateway
from app.models.schemas import ChatMessage, JobRecord, JobStatus, Role

router = APIRouter(prefix="/jobs", tags=["jobs"])

# In-memory job store. In production this is Celery/ARQ + Redis/Postgres,
# so jobs survive restarts and can run on separate worker processes.
_jobs: dict[str, JobRecord] = {}


async def _run_summarization_job(job_id: str, text: str, gateway: LLMGateway) -> None:
    _jobs[job_id].status = JobStatus.running
    try:
        messages = [
            ChatMessage(
                role=Role.user,
                content=f"Summarize the following text in 3-5 concise bullet points:\n\n{text}",
            )
        ]
        result, provider_used, _ = await gateway.complete(messages=messages, max_tokens=512)
        _jobs[job_id].status = JobStatus.completed
        _jobs[job_id].result = {"summary": result.content, "provider": provider_used}
    except Exception as exc:  # noqa: BLE001 - job runner boundary, must not crash the app
        _jobs[job_id].status = JobStatus.failed
        _jobs[job_id].error = str(exc)


@router.post("/summarize", response_model=JobRecord)
async def submit_summarization_job(
    text: str,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    gateway: LLMGateway = Depends(get_gateway),
) -> JobRecord:
    job_id = str(uuid.uuid4())
    record = JobRecord(job_id=job_id, status=JobStatus.queued, created_at=datetime.utcnow())
    _jobs[job_id] = record

    background_tasks.add_task(_run_summarization_job, job_id, text, gateway)
    return record


@router.get("/{job_id}", response_model=JobRecord)
async def get_job_status(
    job_id: str,
    user_id: str = Depends(get_current_user_id),
) -> JobRecord:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
