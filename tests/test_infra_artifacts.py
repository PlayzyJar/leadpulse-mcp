import json
from pathlib import Path

import yaml


def test_ecs_task_definition_matches_fargate_constraints():
    path = Path("infra/ecs-task-definition.json")
    assert path.exists(), "infra/ecs-task-definition.json must exist"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["requiresCompatibilities"] == ["FARGATE"]
    assert data["networkMode"] == "awsvpc"
    assert data["cpu"] == "256"
    assert data["memory"] == "512"

    container = data["containerDefinitions"][0]
    assert container["name"] == "leadpulse-api"
    assert container["portMappings"][0]["containerPort"] == 8000
    assert container["logConfiguration"]["logDriver"] == "awslogs"
    assert container["logConfiguration"]["options"]["awslogs-group"] == "/ecs/leadpulse-mcp"
    assert "http://127.0.0.1:8000/health" in " ".join(container["healthCheck"]["command"])

    env_names = {item["name"] for item in container.get("environment", [])}
    for secret_name in ("DATABASE_URL", "WEBHOOK_SECRET", "GEMINI_API_KEY", "AWS_S3_BUCKET"):
        assert secret_name not in env_names

    secret_names = {item["name"]: item["valueFrom"] for item in container.get("secrets", [])}
    for secret_name in ("DATABASE_URL", "WEBHOOK_SECRET", "GEMINI_API_KEY", "AWS_S3_BUCKET"):
        assert secret_name in secret_names
        assert ":ssm:" in secret_names[secret_name]
        assert f":parameter/leadpulse/{secret_name}" in secret_names[secret_name]


def test_github_actions_workflow_exists_with_pgvector_and_ecs_steps():
    path = Path(".github/workflows/ci-cd-ecs.yml")
    assert path.exists(), ".github/workflows/ci-cd-ecs.yml must exist"
    content = path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(content)

    assert "jobs" in workflow
    assert workflow.get("permissions", {}).get("contents") == "read"
    assert "test-and-evals" in workflow["jobs"]
    assert "deploy-ecs" in workflow["jobs"]

    test_job = workflow["jobs"]["test-and-evals"]
    assert test_job["services"]["postgres"]["image"] == "pgvector/pgvector:pg16"
    assert "pg_isready -U leadpulse -d leadpulse" in test_job["services"]["postgres"]["options"]
    assert "ruff check ." in content
    assert "pytest tests/ evals/ -v" in content
    assert "EVAL_MODE: deterministic" in content
    assert "secrets.AWS_ACCESS_KEY_ID" in content
    assert "secrets.AWS_SECRET_ACCESS_KEY" in content
    assert "secrets.AWS_ACCOUNT_ID" in content
    assert "^[0-9]{12}$" in content
    assert "amazon-ecr-login" in content
    assert "amazon-ecs-render-task-definition" in content
    assert "amazon-ecs-deploy-task-definition" in content
    assert "wait-for-service-stability: true" in content


def test_aws_setup_guide_and_readme_contain_required_sections():
    guide = Path("docs/aws-setup-guide.md")
    assert guide.exists(), "docs/aws-setup-guide.md must exist"
    guide_text = guide.read_text(encoding="utf-8")
    assert "Passo 0" in guide_text
    assert "Budgets" in guide_text
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in guide_text
    assert "ecsTaskExecutionRole" in guide_text
    assert "leadpulseTaskRole" in guide_text
    assert "iam:PassedToService" in guide_text
    assert "SecureString" in guide_text
    assert "<SEU_IP>/32" in guide_text
    assert "ingest_kb.py" in guide_text
    assert "desired-count 0" in guide_text
    assert "desired-count 2" in guide_text

    readme = Path("README.md")
    assert readme.exists(), "README.md must exist"
    readme_text = readme.read_text(encoding="utf-8")
    assert "PlayzyJar/leadpulse-mcp" in readme_text
    assert "to_tsvector('simple'" in readme_text
    assert "websearch_to_tsquery('simple'" in readme_text
    assert ".local_s3/evals/reports/" in readme_text
    assert "20/20" in readme_text
    assert "100%" in readme_text
    assert "docs/aws-setup-guide.md" in readme_text
    for tool_name in ("consultar_lead", "buscar_politica_rag", "simular_score_lead"):
        assert tool_name in readme_text
