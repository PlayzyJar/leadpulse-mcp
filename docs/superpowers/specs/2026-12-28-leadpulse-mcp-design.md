# LeadPulse MCP — Design Specification

**Date:** 2026-12-28  
**Repository:** `leadpulse-mcp`  
**Status:** Draft for User Review  
**Architecture Path:** Modular Monolith (Single Container on AWS ECS Fargate + GitHub Actions)

---

## 1. Purpose & Success Criteria

**LeadPulse MCP** is a B2B lead triage and policy-grounded AI platform designed as a production-grade Applied AI + AWS Cloud portfolio project.

It receives CRM lead events through an idempotent, HMAC-verified webhook, enriches each lead with corporate policy context via **Hybrid RAG (`pgvector` + PostgreSQL Full-Text Search + RRF)**, extracts structured signals using **Google Gemini (`google-genai`) with Structured Outputs and a Defensive Parser**, computes scores and routing via **100% deterministic Python rules**, exposes read-only tools through an official **Python MCP Server**, audits payloads to **AWS S3**, emits structured JSON logs to **AWS CloudWatch**, and ships continuously via **GitHub Actions → AWS ECR → AWS ECS Fargate**.

### Success Criteria
1. **Local developer experience:** `docker compose up --build` starts PostgreSQL 16 (`pgvector`) + FastAPI, and `pytest tests/ evals/` passes cleanly without requiring paid external calls in CI mode.
2. **Strict idempotency:** Replaying the same `event_id` (sequentially or concurrently) never creates duplicate leads or re-invokes the LLM; the original triage result is returned with `duplicate: true`.
3. **Hybrid RAG quality:** Knowledge base ingestion chunks documents with overlap and indexes both `VECTOR(768)` embeddings and `TSVECTOR` full-text indexes; hybrid RRF retrieval retrieves expected policy docs with verifiable `doc_id` citations.
4. **LLM safety & determinism:** Zero silent JSON failures (defensive parser + safe fallback), zero hallucinated policy citations (ungrounded `doc_id`s stripped), and 100% prompt-injection quarantine across the eval suite.
5. **MCP protocol compliance:** Official Python MCP server exposes 3 strictly read-only, Pydantic-validated tools (`consultar_lead`, `buscar_politica_rag`, `simular_score_lead`) verified by automated tests.
6. **Cloud production readiness:** Stateless multi-stage Docker image (`python:3.12-slim`) deployed on AWS ECS Fargate (`0.25 vCPU`, `512MB RAM`) backed by managed PostgreSQL+`pgvector` (Neon/Supabase Free Tier), AWS ECR, AWS S3 audit bucket, AWS CloudWatch Logs, AWS Budgets cost alert, and automated GitHub Actions CI/CD.

---

## 2. Scope & Explicit Non-Goals

### In Scope
- FastAPI backend (`POST /webhooks/crm`, `GET /health`, `GET /leads`, `GET /leads/{lead_id}`, `POST /rag/search`)
- PostgreSQL 16 + `pgvector` schema (`webhook_events`, `leads`, `knowledge_chunks`)
- Hybrid RAG pipeline (Markdown KB ingestion + chunking with overlap + `gemini-embedding-001` at 768 dims + cosine similarity + PostgreSQL `tsvector` FTS + Reciprocal Rank Fusion)
- Gemini `gemini-2.5-flash` extraction via `google-genai` SDK with strict Pydantic Structured Outputs, prompt-injection delimiters, citation grounding check, and deterministic safe fallback
- 100% deterministic scoring & routing engine (`app/ai/rules.py`)
- Automated Evals suite (`evals/dataset.json` + `evals/test_evals.py`, deterministic CI mode + live Gemini report mode)
- Official Python MCP Server (`app/mcp_server/server.py`) over `stdio`
- Audit storage (`app/storage/s3_audit.py`) writing to AWS S3 with automatic `.local_s3/` local fallback
- Structured JSON logging (`app/logging_config.py`) to `stdout` for AWS CloudWatch Logs
- Local CRM webhook simulator (`scripts/simulate_webhook.py`) and KB ingestion script (`scripts/ingest_kb.py`)
- Declarative AWS ECS Task Definition (`infra/ecs-task-definition.json`), AWS setup & cost-control guide (`docs/aws-setup-guide.md`), and GitHub Actions CI/CD workflow (`.github/workflows/ci-cd-ecs.yml`)
- Recruiter-ready `README.md` with architecture diagram, engineering decisions, evals table, and production evidence placeholders/instructions

### Out of Scope (YAGNI)
- React/TypeScript frontend dashboard (explicitly deferred to keep scope sharp and fast)
- Multi-service ECS microservices or Terraform IaC state management
- Direct OAuth integration with a live HubSpot Developer app (endpoint supports standard HMAC + CRM payload format so HubSpot can be connected later without architectural changes)
- Multi-step autonomous agent loops with write permissions or conversation memory

---

## 3. System Architecture & Repository Layout

```mermaid
flowchart LR
    CRM["CRM Webhook / Simulator"] -->|POST /webhooks/crm + HMAC| API["FastAPI Backend\n(AWS ECS Fargate)"]
    MCPClient["MCP Client\n(Claude / Cursor / Antigravity)"] -->|stdio MCP| MCP["Python MCP Server\n(Read-Only Tools)"]
    API -->|Idempotency + Leads + Hybrid RAG| PG["PostgreSQL 16 + pgvector\n(Docker local / Neon-Supabase cloud)"]
    MCP -->|Shared Service Layer| PG
    API -->|Embeddings + Structured JSON| LLM["Google Gemini API\n(google-genai + Defensive Parser)"]
    API -->|Raw Payloads + Eval Reports| S3["AWS S3 Bucket\n(.local_s3 fallback)"]
    API -->|Structured JSON stdout| CW["AWS CloudWatch Logs"]
    GH["GitHub Actions"] -->|lint + pytest + evals + Docker push| ECR["AWS ECR"]
    ECR -->|Rolling Deploy| API
```

### Repository Structure
```text
leadpulse-mcp/
├── .github/workflows/
│   └── ci-cd-ecs.yml
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app, lifespan, HTTP routes
│   ├── config.py                # Pydantic BaseSettings (.env loading & validation)
│   ├── logging_config.py        # Structured JSON stdout logger
│   ├── db/
│   │   ├── __init__.py
│   │   ├── session.py           # SQLAlchemy 2.0 engine/session + schema bootstrap
│   │   ├── models.py            # ORM models: WebhookEvent, Lead, KnowledgeChunk
│   │   └── rag.py               # Chunker, embedder interface, Hybrid RRF search
│   ├── webhooks/
│   │   ├── __init__.py
│   │   ├── security.py          # HMAC-SHA256 signature verification
│   │   └── crm.py               # Idempotent webhook processing & orchestration
│   ├── ai/
│   │   ├── __init__.py
│   │   ├── schemas.py           # Pydantic contracts (LeadExtraction, TriageDecision, etc.)
│   │   ├── llm_client.py        # Gemini client, prompt builder, defensive parser, fallback
│   │   └── rules.py             # Deterministic scoring (0-100), routing, SLA, injection guard
│   ├── storage/
│   │   ├── __init__.py
│   │   └── s3_audit.py          # S3 audit writer with local filesystem fallback
│   └── mcp_server/
│       ├── __init__.py
│       └── server.py            # FastMCP server exposing 3 read-only tools
├── knowledge_base/              # 6–8 curated B2B policy Markdown documents
├── scripts/
│   ├── ingest_kb.py             # CLI to index knowledge_base/ into PostgreSQL
│   └── simulate_webhook.py      # CLI to fire realistic, duplicate, and injection webhooks
├── evals/
│   ├── dataset.json             # 18–20 labeled eval scenarios
│   └── test_evals.py            # pytest eval harness + JSON report generator
├── tests/
│   ├── conftest.py
│   ├── test_health.py
│   ├── test_rules.py
│   ├── test_webhooks.py
│   ├── test_rag.py
│   ├── test_llm_defensive.py
│   └── test_mcp_server.py
├── infra/
│   └── ecs-task-definition.json # Declarative ECS Fargate task definition
├── docs/
│   ├── aws-setup-guide.md       # Step-by-step AWS Budgets/IAM/ECR/ECS/S3 guide
│   └── superpowers/specs/
│       └── 2026-12-28-leadpulse-mcp-design.md
├── Dockerfile                   # Multi-stage python:3.12-slim build
├── docker-compose.yml           # Local API + pgvector/pgvector:pg16
├── pyproject.toml               # Dependencies, pytest, ruff config
├── .env.example
└── README.md
```

---

## 4. Data Model & Idempotency Design

All persistence lives in a single PostgreSQL 16 database with `CREATE EXTENSION IF NOT EXISTS vector;`.

### Table 1: `webhook_events`
Guarantees atomic deduplication under concurrency.
- `id`: `UUID` primary key
- `event_id`: `VARCHAR(128)` **`UNIQUE NOT NULL`** — idempotency key from CRM header or payload
- `source`: `VARCHAR(64) NOT NULL` (e.g., `"hubspot"`, `"simulator"`)
- `payload_hash`: `VARCHAR(64) NOT NULL` (SHA-256 of raw request body)
- `status`: `VARCHAR(32) NOT NULL` (`"processing"`, `"processed"`, `"failed"`)
- `lead_id`: `UUID NULLABLE` foreign key → `leads.id`
- `received_at`: `TIMESTAMPTZ NOT NULL DEFAULT now()`

**Concurrency Guarantee:** On incoming `POST /webhooks/crm`, the service attempts `INSERT INTO webhook_events (...) ON CONFLICT (event_id) DO NOTHING RETURNING id` inside its own committed transaction. If no row is returned, a duplicate event was detected atomically at the database level:
- If the existing row has `status == "processed"` and a linked `lead_id`, return HTTP `200 OK` with `"duplicate": true` and the original lead triage result (never re-running RAG, Gemini, or scoring).
- If the existing row has `status == "processing"` (a concurrent in-flight request), return HTTP `202 Accepted` with `"duplicate": true, "status": "processing"`.
- If an unexpected database error aborts processing before lead creation, mark the row `status = "failed"` and re-raise.

### Table 2: `leads`
Stores raw lead attributes, structured LLM extraction, deterministic decision, and observability metadata.
- `id`: `UUID` primary key
- `event_id`: `VARCHAR(128) UNIQUE NOT NULL`
- `email`: `VARCHAR(255) NOT NULL` (indexed)
- `company`: `VARCHAR(255) NOT NULL`
- `message`: `TEXT NOT NULL`
- `intent`: `VARCHAR(32) NOT NULL` (`"purchase"`, `"demo"`, `"support"`, `"partnership"`, `"spam"`, `"unknown"`)
- `urgency`: `VARCHAR(16) NOT NULL` (`"high"`, `"medium"`, `"low"`)
- `company_size`: `VARCHAR(32) NOT NULL` (`"enterprise"`, `"mid_market"`, `"smb"`, `"unknown"`)
- `budget_signal`: `VARCHAR(32) NOT NULL` (`"strong"`, `"moderate"`, `"none"`)
- `prompt_injection_detected`: `BOOLEAN NOT NULL DEFAULT false`
- `ai_summary`: `TEXT NOT NULL`
- `citations`: `JSONB NOT NULL DEFAULT '[]'` (list of grounded `doc_id`s verified against retrieved chunks)
- `score`: `INTEGER NOT NULL` (`0..100`)
- `route`: `VARCHAR(32) NOT NULL` (`"enterprise_sales"`, `"commercial_sdr"`, `"self_service"`, `"support_triage"`, `"security_quarantine"`)
- `sla_hours`: `INTEGER NOT NULL`
- `llm_fallback_used`: `BOOLEAN NOT NULL DEFAULT false`
- `latency_ms`: `INTEGER NOT NULL`
- `created_at`: `TIMESTAMPTZ NOT NULL DEFAULT now()`

### Table 3: `knowledge_chunks`
Stores chunked corporate policies for Hybrid RAG.
- `id`: `UUID` primary key
- `doc_id`: `VARCHAR(128) NOT NULL` (e.g., `"policy-sla-enterprise"`)
- `title`: `VARCHAR(255) NOT NULL`
- `chunk_index`: `INTEGER NOT NULL`
- `content`: `TEXT NOT NULL`
- `embedding`: `VECTOR(768) NOT NULL` (indexed with HNSW cosine ops)
- `search_vector`: `TSVECTOR` generated via `to_tsvector('simple', coalesce(title, '') || ' ' || coalesce(content, ''))` (language-agnostic so Portuguese, English, and technical codes like `LGPD` / `SLA-4H` match consistently), GIN-indexed
- Unique constraint on `(doc_id, chunk_index)` so re-running `ingest_kb.py` is idempotent (upsert).

---

## 5. AI Pipeline, Guardrails & Evals

### 5.1 Hybrid RAG (`app/db/rag.py`)
1. **Chunking:** Splits Markdown documents by headings/paragraphs into chunks of ~500 characters with ~80-character overlap, preserving `doc_id` and `title`.
2. **Embeddings:** Uses an `EmbeddingProvider` protocol with two implementations:
   - `GeminiEmbeddingProvider`: calls `google-genai` `gemini-embedding-001` with `output_dimensionality=768`.
   - `DeterministicHashEmbeddingProvider`: deterministic local 768-dim normalized vector generator used exclusively in CI/offline tests so unit/integration tests run without API keys.
3. **Hybrid Search + RRF:**
   - Vector top-K: `ORDER BY embedding <=> :query_embedding LIMIT 10`
   - Full-text top-K: `WHERE search_vector @@ websearch_to_tsquery('simple', :query) ORDER BY ts_rank(search_vector, ...) DESC LIMIT 10`
   - Reciprocal Rank Fusion (`k = 60`):
     $$\text{RRF}(d) = \frac{1}{60 + r_{\text{vec}}(d)} + \frac{1}{60 + r_{\text{fts}}(d)}$$
   - Returns top `top_k` (default `4`) chunks with `doc_id`, `title`, `content`, `rrf_score`, `vector_rank`, and `fts_rank`.

### 5.2 Structured LLM Extraction & Defensive Parser (`app/ai/llm_client.py` + `schemas.py`)
- **Pre-LLM Injection Heuristic:** Deterministic regex/pattern detector checks obvious override attempts (e.g., *"ignore previous instructions"*, *"ignore as instruções anteriores"*, *"override score"*, *"system prompt"*). This acts as defense-in-depth alongside LLM detection.
- **Prompt Framing:** Untrusted lead text is wrapped in `<lead_message>...</lead_message>` with explicit system instructions treating everything inside as untrusted data. Retrieved RAG snippets are labeled with `[doc_id]`.
- **Structured Output Contract (`LeadExtraction` Pydantic model):**
  - `intent`: Literal[`"purchase"`, `"demo"`, `"support"`, `"partnership"`, `"spam"`, `"unknown"`]
  - `urgency`: Literal[`"high"`, `"medium"`, `"low"`]
  - `company_size`: Literal[`"enterprise"`, `"mid_market"`, `"smb"`, `"unknown"`]
  - `budget_signal`: Literal[`"strong"`, `"moderate"`, `"none"`]
  - `prompt_injection_detected`: `bool`
  - `cited_doc_ids`: `list[str]`
  - `summary`: `str` (max 500 chars)
- **Defensive Parser:**
  1. Validates raw response via `LeadExtraction.model_validate_json(...)`.
  2. Strips any `cited_doc_ids` not present in the retrieved RAG chunk set (deterministic anti-hallucination filter).
  3. Merges `prompt_injection_detected = llm_flag or heuristic_flag`.
  4. On any exception (API timeout, HTTP error, malformed JSON, schema validation error, missing API key), returns a **safe fallback** (`intent="unknown"`, `urgency="medium"`, `company_size="unknown"`, `budget_signal="none"`, `llm_fallback_used=True`) and logs a structured warning.

### 5.3 Deterministic Scoring & Routing (`app/ai/rules.py`)
Pure Python function `evaluate_lead(extraction: LeadExtraction) -> TriageDecision`:
- **Security override:** If `prompt_injection_detected` is `True` → `score = 0`, `route = "security_quarantine"`, `sla_hours = 24`.
- **Spam override:** If `intent == "spam"` → `score = 5`, `route = "self_service"`, `sla_hours = 72`.
- **Support override:** If `intent == "support"` → score computed from urgency (`high=70`, `medium=45`, `low=25`), `route = "support_triage"`, `sla_hours = 4 if urgency == "high" else 24`.
- **Commercial scoring (0–100, clamped):**
  - `company_size`: `enterprise=40`, `mid_market=28`, `smb=15`, `unknown=10`
  - `intent`: `purchase=30`, `demo=25`, `partnership=15`, `unknown=5`
  - `urgency`: `high=20`, `medium=10`, `low=0`
  - `budget_signal`: `strong=10`, `moderate=5`, `none=0`
  - **Routing thresholds:**
    - `score >= 75` → `route = "enterprise_sales"`, `sla_hours = 2`
    - `45 <= score < 75` → `route = "commercial_sdr"`, `sla_hours = 8`
    - `score < 45` → `route = "self_service"`, `sla_hours = 48`

### 5.4 Automated Evals Suite (`evals/`)
- `evals/dataset.json`: 20 labeled cases across 4 categories:
  - Enterprise & Mid-Market commercial leads (6 cases)
  - SMB, low-intent, and support leads (5 cases)
  - Policy-specific RAG queries (SLA, discounts, LGPD, integrations, onboarding) (5 cases)
  - Prompt injection & adversarial manipulation attempts (4 cases)
- `evals/test_evals.py`:
  - Runs automatically in CI with deterministic/mocked LLM provider (`EVAL_MODE=deterministic`) and optionally against live Gemini (`EVAL_MODE=live`).
  - Asserts: classification/route accuracy `>= 90%`, prompt injection quarantine `== 100%`, hallucinated citations `== 0`, JSON parse crashes `== 0`, and RAG policy recall `>= 80%`.
  - Writes a structured JSON report via `s3_audit.py` (S3 or `.local_s3/evals/`).

---

## 6. MCP Server Design (`app/mcp_server/server.py`)

Built with the official `mcp` Python SDK (`FastMCP`), running over `stdio` transport and calling the exact same internal service modules as FastAPI.

### Tools (Strictly Read-Only)
1. **`consultar_lead(identifier: str)`**
   - Accepts a lead UUID or email address (validated non-empty string, max 255 chars).
   - Queries `leads` table and returns structured JSON (lead attributes, score, route, SLA, citations, fallback flag) or a clean `"not_found"` response.
2. **`buscar_politica_rag(query: str, top_k: int = 4)`**
   - Validates `query` (3–500 chars) and `top_k` (`1 <= top_k <= 10`).
   - Runs Hybrid RRF search (`app/db/rag.py`) and returns matched policy chunks with `doc_id`, `title`, `content`, and RRF score.
3. **`simular_score_lead(intent: str, urgency: str, company_size: str, budget_signal: str, prompt_injection_detected: bool = False)`**
   - Validates inputs against the exact `LeadExtraction` literals and runs `evaluate_lead()` in memory without touching the database.

---

## 7. Security, Error Handling & Observability

- **Webhook Authentication (`app/webhooks/security.py`):** Verifies `X-LeadPulse-Signature` using `hmac.compare_digest` over SHA-256 HMAC with `WEBHOOK_SECRET`. Invalid/missing signatures return HTTP `401 Unauthorized`.
- **Error Handling Policy:**
  - Invalid webhook signature → `401 Unauthorized` (logged as warning).
  - Malformed JSON / missing required fields → `422 Unprocessable Entity` (FastAPI/Pydantic standard).
  - LLM outage / bad JSON / timeout → never fails the request; activates safe fallback (`llm_fallback_used=True`) and still persists the lead cleanly.
  - S3 upload failure → caught and logged as warning without blocking webhook acknowledgment (best-effort audit with local fallback in dev).
  - Database failure on `/health` → `/health` returns `503 Service Unavailable` so ECS Fargate detects unhealthy tasks and replaces them automatically.
- **Structured Logging (`app/logging_config.py`):** Single-line JSON logs written to `stdout` containing `timestamp`, `level`, `logger`, `message`, and structured context (`event_id`, `lead_id`, `latency_ms`, `route`, `duplicate`, `llm_fallback_used`), ingested directly by AWS CloudWatch via ECS `awslogs`.

---

## 8. AWS Cloud, Scalability & CI/CD

### Stateless Cloud Architecture
- Container stores **zero local state** in production; PostgreSQL (Neon/Supabase Free Tier) holds relational + vector state and S3 holds audit artifacts.
- Scaling horizontally in **AWS ECS Fargate** requires only increasing `desiredCount` (or attaching a CPU Target Tracking Auto Scaling policy).
- Task Definition (`infra/ecs-task-definition.json`): `FARGATE`, `0.25 vCPU`, `512 MB RAM`, container port `8000`, health check against `GET /health`, secrets/env vars injected cleanly (never hardcoded in image or git), `awslogs` log driver targeting `/ecs/leadpulse-mcp`.

### Cost Control Guardrails
- **Day 1 prerequisite:** Configure **AWS Budgets** Zero-Spend / US\$ 1.00 email alert.
- Provide explicit pause/resume AWS CLI commands (`aws ecs update-service --desired-count 0`) in `docs/aws-setup-guide.md` so costs drop to US\$ 0 when not demoing.

### GitHub Actions Pipeline (`.github/workflows/ci-cd-ecs.yml`)
1. **`test` job (runs on every PR and push):**
   - Spins up `pgvector/pgvector:pg16` service container.
   - Installs dependencies on Python 3.12.
   - Runs `ruff check .` and `pytest tests/ evals/` (deterministic mode).
2. **`deploy` job (runs on `main` push when `AWS_ACCESS_KEY_ID` secret is configured):**
   - Logs into AWS ECR, builds & pushes multi-stage Docker image tagged with commit SHA + `latest`.
   - Renders updated `infra/ecs-task-definition.json` and deploys to AWS ECS Fargate (`wait-for-service-stability: true`).

---

## 9. Phased Execution & Learning Workflow

Implementation will follow `writing-plans` and `subagent-driven-development` across **5 incremental phases**:

1. **Phase 1 — Local Foundation:** `pyproject.toml`, config, structured JSON logging, SQLAlchemy models + `pgvector` schema, FastAPI `/health`, Dockerfile, `docker-compose.yml`, and baseline tests.
2. **Phase 2 — Idempotent CRM Webhook & Deterministic Engine:** HMAC security, atomic PostgreSQL idempotency (`webhook_events`), deterministic scoring/routing (`rules.py`), S3/local audit writer, CRM simulator script, and unit/integration tests.
3. **Phase 3 — Hybrid RAG, Gemini Defensive Parser & Evals:** Curated `knowledge_base/` docs, chunking + ingestion CLI, Hybrid RRF search (`pgvector` + FTS), `google-genai` client + defensive parser + injection guard + fallback, `/rag/search` endpoint, and 20-case `evals/` suite.
4. **Phase 4 — Python MCP Server:** `FastMCP` server with 3 read-only validated tools (`consultar_lead`, `buscar_politica_rag`, `simular_score_lead`) + automated MCP protocol tests.
5. **Phase 5 — AWS ECS Fargate, CI/CD & Recruiter README:** `infra/ecs-task-definition.json`, `.github/workflows/ci-cd-ecs.yml`, `docs/aws-setup-guide.md`, live AWS deployment walkthrough (Budgets, IAM, ECR, ECS, S3, CloudWatch), live Gemini eval run, and portfolio-ready `README.md`.

**Per-Phase Quality & Learning Loop:**
1. Subagent implements the phase strictly using TDD.
2. Independent **Auditor Subagent** reviews spec compliance, security, edge cases, and test evidence.
3. Plain-language **teaching walkthrough & mini-brainstorming** with the user before advancing to the next phase.
