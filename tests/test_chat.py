import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app

HEADERS = {"X-API-Key": "test-user-123"}


@pytest.mark.asyncio
async def test_chat_completion_falls_back_to_mock():
    # No API keys configured in test env -> gateway should fall back to mock
    # provider automatically and still return a valid response.
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/chat/completions",
            headers=HEADERS,
            json={"messages": [{"role": "user", "content": "Hello there"}]},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["provider_used"] == "mock"
    assert "Hello there" in body["content"]
    assert body["usage"]["total_tokens"] > 0


@pytest.mark.asyncio
async def test_chat_completion_requires_api_key():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/chat/completions",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_chat_completion_rejects_empty_messages():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/chat/completions",
            headers=HEADERS,
            json={"messages": []},
        )

    assert response.status_code == 422
