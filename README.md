# LLM Gateway API

I built this to get hands-on with FastAPI for LLM-backed features, since
that's where most backend hiring is heading right now, and to go beyond a
toy demo into something that actually looks production-shaped.

Instead of another "hello world, call OpenAI, done" demo, I wanted something
that actually looks like what a small platform team would build if they had
to support more than one LLM vendor in production — because that's the part
most tutorials skip.

It runs with **no API keys at all**. There's a mock provider wired in as the
final fallback, so you can clone it, run it, and poke every endpoint before
you ever touch a real key. Add `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` /
`GROK_API_KEY` later and it just starts using them.

## What's actually in here

- **A provider gateway, not a single API call.** `app/llm/gateway.py` routes
  requests to Anthropic, OpenAI, Grok, or the mock provider through one
  shared interface, and falls back automatically if a provider errors out,
  rate-limits, or times out. This is basically the same adapter/factory
  pattern I used at my last job for switching between telecom providers —
  turns out it maps almost 1:1 onto LLM vendors.
- **Real streaming**, not a fake typing effect. `/chat/stream` streams
  actual tokens back over SSE as the model generates them.
- **A working RAG pipeline** — upload a doc, it gets chunked and embedded,
  then queries retrieve the relevant chunks and get fed to the model as
  context. The vector store is in-memory here (numpy + cosine similarity)
  but it's built behind the same `upsert()` / `search()` shape Qdrant or
  pgvector would use, so swapping it out later isn't a rewrite.
- **Structured output that's actually validated.** `/chat/extract` forces
  the model to return JSON matching a Pydantic schema, and if it messes up
  the JSON, the validation error gets fed back to the model and it retries.
  I got tired of seeing projects that just trust raw LLM text and hope for
  the best.
- **Background jobs for anything slow.** Summarizing a long doc shouldn't
  block a request for 20 seconds, so `/jobs/summarize` kicks it off, hands
  back a job ID immediately, and you poll for the result.
- **Token and cost tracking per user.** Every response comes back with real
  token counts and an estimated dollar cost, and there's a daily budget
  check per API key so one user can't blow through your LLM bill.

## How it's laid out

```
Client
  │
  ▼
FastAPI routes (chat / rag / jobs)
  │
  ├── LLMGateway ──> AnthropicProvider ──┐
  │                  OpenAIProvider      ├─> shared LLMProvider interface, fallback chain
  │                  GrokProvider        │
  │                  MockProvider ───────┘
  │
  ├── VectorStore (chunk → embed → search) ──> RAG pipeline
  │
  └── UsageTracker (per-user token/cost budget)
```

Every provider is just a class implementing `complete()` and `stream()`.
Adding a new one (I added Grok after starting this — took about 15 minutes)
is one new file, one line in the registry, done. Nothing else in the app
needs to know or care.

## Running it

```bash
cp .env.example .env          # optional — add keys if you have them
pip install -r requirements.txt
uvicorn app.main:app --reload
```

or with Docker:

```bash
docker compose up --build
```

Once it's running: http://localhost:8000/docs — that's FastAPI's built-in
Swagger UI, you can hit every endpoint from the browser without curl.

**Note on Python versions:** I'd stick to Python 3.11 or 3.12 for this. 

## Tests

```bash
pytest -v
```

All four tests run against the mock provider, so they pass with zero API
keys and no network calls — useful if you want to wire this into CI later.

## Trying the actual endpoints

**Basic chat**
```bash
curl -X POST http://localhost:8000/chat/completions \
  -H "X-API-Key: demo-user" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explain async in one sentence"}]}'
```

**Streaming**
```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "X-API-Key: demo-user" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Count to 5"}]}'
```

**RAG — upload a doc, then ask about it**
```bash
curl -X POST http://localhost:8000/rag/documents \
  -H "X-API-Key: demo-user" -F "file=@notes.txt"

curl -X POST http://localhost:8000/rag/query \
  -H "X-API-Key: demo-user" -H "Content-Type: application/json" \
  -d '{"query": "What does the document say about X?"}'
```

**Background summarization**
```bash
curl -X POST "http://localhost:8000/jobs/summarize?text=...long text..." -H "X-API-Key: demo-user"
# -> {"job_id": "...", "status": "queued"}
curl http://localhost:8000/jobs/<job_id> -H "X-API-Key: demo-user"
```

## Things I simplified on purpose

I wanted this runnable by anyone in five minutes without spinning up
Postgres, Redis, and a vector DB just to try it. So a few pieces are
intentionally lightweight stand-ins for what I'd actually run in
production:

- **Vector store** is in-memory numpy right now — would be Qdrant or
  pgvector in production, same `upsert()`/`search()` shape either way.
- **Embeddings** are a deterministic hash-based stand-in so the whole
  project runs with zero downloads or API calls — would swap in
  sentence-transformers or a real embedding API for actual semantic search.
- **Background jobs** use FastAPI's `BackgroundTasks` — would be
  Celery or ARQ with Redis once jobs need to survive a restart or run on
  separate workers.
- **Usage tracking** is in-memory — would be Redis with a daily TTL so it
  works across multiple app instances.
- **Auth** is just an API key in a header standing in for a user ID — would
  be real JWT/OAuth2 in production.

None of these are hard swaps — that was kind of the point of building it
this way. The interfaces don't change, just what's behind them.

## Stack

FastAPI, Pydantic v2, async/await throughout, SSE for streaming, numpy for
vector search, pytest + httpx for async tests, Docker for packaging.