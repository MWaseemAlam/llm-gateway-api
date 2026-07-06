import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app

HEADERS = {"X-API-Key": "test-user-123"}


@pytest.mark.asyncio
async def test_upload_and_query_document():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        upload_response = await client.post(
            "/rag/documents",
            headers=HEADERS,
            files={"file": ("notes.txt", b"FastAPI is an async Python web framework.")},
        )
        assert upload_response.status_code == 200
        assert upload_response.json()["chunks_created"] >= 1

        query_response = await client.post(
            "/rag/query",
            headers=HEADERS,
            json={"query": "What is FastAPI?", "top_k": 2},
        )
        assert query_response.status_code == 200
        body = query_response.json()
        assert "answer" in body
        assert len(body["sources"]) >= 1
