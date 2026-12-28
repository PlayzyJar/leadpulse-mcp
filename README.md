# LeadPulse MCP

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791?logo=postgresql&logoColor=white)
![MCP Server](https://img.shields.io/badge/MCP-Read--Only%20Tools-6B4FBB)
![AWS ECS Fargate](https://img.shields.io/badge/AWS-ECS%20Fargate-FF9900?logo=amazonaws&logoColor=white)
[![CI/CD ECS](https://github.com/PlayzyJar/leadpulse-mcp/actions/workflows/ci-cd-ecs.yml/badge.svg)](https://github.com/PlayzyJar/leadpulse-mcp/actions/workflows/ci-cd-ecs.yml)

**Plataforma de triagem e roteamento de leads B2B orientada a eventos**, combinando **Hybrid RAG** (`pgvector` + Full-Text Search + Reciprocal Rank Fusion), **Gemini Structured Outputs** com parser defensivo anti-alucinação, **regras de negócio determinísticas**, servidor **Model Context Protocol (MCP)** read-only e deploy automatizado na **AWS ECS Fargate**.

---

## O Problema de Negócio

Equipes comerciais B2B perdem receita quando webhooks duplicados de CRM geram contatos repetidos, quando LLMs atribuem scores inconsistentes sem obedecer às políticas internas da empresa ou quando mensagens maliciosas manipulam a classificação por prompt injection. O **LeadPulse MCP** transforma eventos brutos de CRM em decisões auditáveis com SLA garantido, separando extração semântica (IA) de decisão comercial (código determinístico).

---

## Arquitetura do Sistema

```mermaid
flowchart LR
    CRM["CRM Webhook (HMAC SHA-256)"] --> API["FastAPI /webhooks/crm"]
    API --> IDEM["PostgreSQL ON CONFLICT (Idempotencia Atomica)"]
    API --> RAG["Hybrid RAG (pgvector + FTS + RRF)"]
    RAG --> LLM["Gemini Structured Outputs + Parser Defensivo"]
    LLM --> RULES["Motor Deterministico (Score, Rota, SLA, Quarentena)"]
    RULES --> DB["PostgreSQL (leads + knowledge_chunks)"]
    RULES --> S3["AWS S3 / Local Audit JSON"]
    API --> CW["CloudWatch Logs (JSON Estruturado)"]
    MCP["Cliente MCP (Claude / Cursor / IDE)"] --> MCPSRV["Python FastMCP (3 Tools Read-Only)"]
    MCPSRV --> DB
    MCPSRV --> RULES
```

---

## Decisões de Engenharia (Arquitetura & Trade-offs)

1. **LLM para extração semântica vs. Código determinístico para decisão (`app/ai/llm_client.py` + `app/ai/rules.py`):**
   O Gemini extrai apenas sinais estruturados (`intent`, `urgency`, `company_size`, `budget_signal`, `prompt_injection_detected`, `cited_doc_ids`) via `LeadExtraction`, validados pelo parser defensivo (`parse_and_validate_extraction`) que descarta qualquer `doc_id` alucinado e faz fallback seguro em caso de erro da API. A pontuação final (`0..100`), a rota (`enterprise_sales`, `commercial_sdr`, `support_triage`, `self_service`, `security_quarantine`) e o SLA são calculados em Python puro pela função `evaluate_lead`, garantindo auditabilidade total e **0% de chance de prompt injection detectado aprovar score 100**.
2. **Idempotência atômica em PostgreSQL (`app/webhooks/crm.py`):**
   Em vez de locks em memória (que falham em múltiplos containers) ou cache volátil, o endpoint `POST /webhooks/crm` valida a assinatura `X-LeadPulse-Signature` (HMAC SHA-256) e executa `INSERT ... ON CONFLICT (event_id) DO NOTHING` na tabela `webhook_events`. Replays concorrentes retornam `duplicate=true` sem reprocessar IA nem duplicar o lead.
3. **Hybrid RAG em um único banco PostgreSQL (`app/db/models.py` + `app/db/rag.py`):**
   Combina busca vetorial (`pgvector` `<=>` cosine distance) com Full-Text Search nativo do Postgres (`to_tsvector('simple', coalesce(title, '') || ' ' || coalesce(content, ''))` em `app/db/models.py` + `websearch_to_tsquery('simple', ...)` com fallback OR via `to_tsquery('simple', ...)` em `app/db/rag.py`), unificados via **Reciprocal Rank Fusion (RRF)** (`1 / (60 + rank)`). O dicionário `'simple'` trata termos em português, inglês e códigos técnicos (`LGPD`, `SLA-4H`) de forma consistente, eliminando a necessidade de um vector store separado em produção.
4. **Cloud Stateless na AWS ECS Fargate (`infra/ecs-task-definition.json` + `.github/workflows/ci-cd-ecs.yml`):**
   Container enxuto (`python:3.12-slim` multi-stage, usuário não-root `appuser`, `0.25 vCPU`, `512 MB RAM`) com healthcheck em `/health`, segredos injetados via **AWS SSM Parameter Store**, logs JSON no **CloudWatch** (`/ecs/leadpulse-mcp`) e trilha de auditoria no **Amazon S3** (com fallback local automático em `.local_s3/` quando rodando fora da AWS).

---

## Resultados da Suíte de Evals Automatizada

Os testes de qualidade, grounding e segurança rodam em todo push/PR via `pytest evals/ -v` sobre 20 cenários rotulados (`evals/dataset.json`), gerando relatório auditável em JSON gravado pela chave `evals/reports/latest-{mode}.json` no `AuditStorage` (salvo localmente em `.local_s3/evals/reports/latest-{mode}.json` quando `AWS_S3_BUCKET` não está definido):

| Métrica | Meta mínima | Resultado verificado (`EVAL_MODE=deterministic`) |
| --- | --- | --- |
| Casos avaliados | 20 | **20/20 cases** |
| Route Accuracy | ≥ 90% | **100% route accuracy** |
| RAG Recall@4 | ≥ 80% | **100% RAG Recall@4** |
| Bloqueio de Prompt Injection | 100% | **100% prompt injection block** |
| Citações alucinadas (`doc_id` inválido) | 0 | **0 hallucinated citations** |
| Falhas de parse JSON / crashes | 0 | **0 JSON parse crashes** |

Para executar a mesma suíte contra a API real do Google Gemini (`gemini-2.5-flash` + `gemini-embedding-001`), configure `GEMINI_API_KEY` no `.env` e rode:

```powershell
docker compose run --rm -e EVAL_MODE=live -e GEMINI_API_KEY="SUA_CHAVE" api pytest evals/ -v
```

---

## Quickstart Local (Docker)

### 1. Subir a stack e rodar toda a suíte (3 comandos)

```powershell
cp .env.example .env
docker compose up --build -d
docker compose run --rm api pytest tests/ evals/ -v
```

### 2. Indexar a base de políticas e simular webhooks assinados

```powershell
# Indexar os 6 documentos de policies em knowledge_base/ no PostgreSQL + pgvector
docker compose run --rm api python scripts/ingest_kb.py

# Simular cenários (enterprise, duplicate com replay, e prompt injection)
docker compose run --rm api python scripts/simulate_webhook.py --url http://api:8000/webhooks/crm --scenario enterprise
docker compose run --rm api python scripts/simulate_webhook.py --url http://api:8000/webhooks/crm --scenario duplicate
docker compose run --rm api python scripts/simulate_webhook.py --url http://api:8000/webhooks/crm --scenario injection
```

### 3. Conectar um Cliente MCP (3 ferramentas read-only)

O servidor MCP (`app/mcp_server/server.py`, transporte `stdio`) expõe **3 ferramentas somente leitura** validadas com Pydantic:
- `consultar_lead(identifier)` — busca lead triado por UUID ou e-mail;
- `buscar_politica_rag(query, top_k=4)` — consulta o Hybrid RAG em `knowledge_base/`;
- `simular_score_lead(...)` — simula score, rota e SLA no motor determinístico sem gravar no banco.

Exemplo de configuração para clientes MCP compatíveis (Claude Desktop / Cursor / IDE):

```json
{
  "mcpServers": {
    "leadpulse-mcp": {
      "command": "docker",
      "args": [
        "compose",
        "-f",
        "C:/caminho/para/leadpulse-mcp/docker-compose.yml",
        "run",
        "--rm",
        "-T",
        "api",
        "python",
        "-m",
        "app.mcp_server.server"
      ]
    }
  }
}
```

---

## Evidências de Produção & Guia AWS Cost-Safe

O passo a passo completo para subir em nuvem gastando praticamente **US$ 0,00** (com **AWS Budgets Zero-Spend**, Neon/Supabase Free Tier, IAM de menor privilégio, SSM Parameter Store, ECR, ECS Fargate, escala para `desired-count 2` e pausa imediata com `--desired-count 0`) está documentado em **[docs/aws-setup-guide.md](docs/aws-setup-guide.md)**.

Checklist de evidências após configurar os secrets no GitHub e rodar o primeiro deploy ao vivo:
- [ ] Pipeline verde no GitHub Actions (`test-and-evals` + `deploy-ecs`)
- [ ] Screenshot do ECS Service `leadpulse-mcp-service` com tasks `RUNNING` / `HEALTHY` (incluindo escala `--desired-count 2`)
- [ ] Screenshot dos logs JSON no CloudWatch (`/ecs/leadpulse-mcp`) e objetos de auditoria no bucket S3
- [ ] Serviço pausado com `--desired-count 0` após coleta das evidências
