# Guia de Deploy Cost-Safe na AWS ECS Fargate — LeadPulse MCP

Este guia foi escrito para quem está subindo uma aplicação Python/FastAPI com **AWS ECS Fargate** pela primeira vez, mantendo o gasto próximo de **US$ 0,00** enquanto você testa, grava demonstrações e mantém o portfólio pronto para entrevistas.

> **Resumo da arquitetura em nuvem:**
> - **Compute:** AWS ECS Fargate (`0.25 vCPU` / `512 MB RAM`, ligado apenas sob demanda)
> - **Banco:** PostgreSQL 16 + `pgvector` no **Neon** ou **Supabase** (Free Tier) — evita o custo fixo de um AWS RDS
> - **Segredos:** AWS SSM Parameter Store (`SecureString` Standard, gratuito)
> - **Auditoria & Logs:** Amazon S3 + CloudWatch Logs (`/ecs/leadpulse-mcp`)
> - **CI/CD:** GitHub Actions (`.github/workflows/ci-cd-ecs.yml`) fazendo build, push no ECR e deploy no ECS

---

## Pré-requisitos locais

1. Conta AWS ativa e **AWS CLI v2** instalada e autenticada (`aws sts get-caller-identity`).
2. > **Dica para Windows / CloudShell:** Os blocos de comandos abaixo usam sintaxe **Bash**. Se você estiver no Windows, a forma mais simples e sem erros é rodar os comandos diretamente no **AWS CloudShell** (ícone `>_` no canto superior direito do Console AWS) ou no **Git Bash / WSL**. Se usar o CloudShell, clone o repositório antes (`git clone https://github.com/PlayzyJar/leadpulse-mcp.git && cd leadpulse-mcp`) para ter `infra/ecs-task-definition.json` e `scripts/` disponíveis localmente.
3. Defina as variáveis de ambiente abaixo para reaproveitar todos os comandos sem erro de digitação:

**Bash (AWS CloudShell / Git Bash / WSL / Linux / macOS):**
```bash
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export AWS_REGION="us-east-1"
export S3_BUCKET="leadpulse-audit-$AWS_ACCOUNT_ID"
```

---

## Passo 0 (Obrigatório antes de tudo): AWS Budgets (Zero-Spend Budget)

Antes de criar **qualquer** recurso na AWS, configure um alerta de orçamento para ser avisado por e-mail caso qualquer centavo comece a ser cobrado:

1. No Console da AWS, abra **Billing and Cost Management** → no menu lateral, clique em **Budgets** → **Create budget**.
2. Selecione **Use a template (simplified)** → **Zero spend budget**.
3. Dê o nome `leadpulse-zero-spend-alert` e informe seu e-mail principal em **Email recipients**.
4. Clique em **Create budget**.

*(Opcional)* Crie também um **Monthly cost budget** de **US$ 1,00** com alertas em 50% (US$ 0,50) e 100% (US$ 1,00). Com isso, é impossível ter surpresa na fatura.

---

## Passo 1: Banco PostgreSQL + pgvector gratuito (Neon ou Supabase)

Em vez de pagar por um Amazon RDS sempre ligado, use um Postgres gerenciado no plano gratuito:

1. Crie um projeto gratuito no **[Neon](https://neon.tech/)** ou **[Supabase](https://supabase.com/)** (preferencialmente na região `us-east-1` / N. Virginia para baixa latência até o ECS).
2. Abra o **SQL Editor** do provedor e habilite a extensão vetorial:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
3. Copie a connection string PostgreSQL e ajuste o prefixo para o driver `psycopg` v3 usado pela aplicação:
   ```text
   postgresql+psycopg://USUARIO:SENHA@HOST:5432/BANCO?sslmode=require
   ```
4. Guarde essa URL para o Passo 3. *(As tabelas `leads`, `webhook_events` e `knowledge_chunks` são criadas automaticamente no startup da API via `init_db()`.)*

---

## Passo 2: IAM com Princípio do Menor Privilégio

Precisamos de **2 roles para o ECS** e **1 usuário programático para o GitHub Actions**:

### 2.1. `ecsTaskExecutionRole` (puxar imagem do ECR, enviar logs e ler SSM)

Crie o trust policy `ecs-trust.json`:
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Service": "ecs-tasks.amazonaws.com" },
      "Action": "sts:AssumeRole"
    }
  ]
}
```

Crie a role e anexe a política gerenciada padrão + permissão restrita ao SSM `/leadpulse/*`:
```bash
aws iam create-role \
  --role-name ecsTaskExecutionRole \
  --assume-role-policy-document file://ecs-trust.json

aws iam attach-role-policy \
  --role-name ecsTaskExecutionRole \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy
```

Crie `ssm-read-policy.json` substituindo `ACCOUNT_ID` pelo seu `AWS_ACCOUNT_ID`:
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["ssm:GetParameters", "ssm:GetParameter"],
      "Resource": "arn:aws:ssm:us-east-1:ACCOUNT_ID:parameter/leadpulse/*"
    }
  ]
}
```
```bash
aws iam put-role-policy \
  --role-name ecsTaskExecutionRole \
  --policy-name LeadPulseSSMRead \
  --policy-document file://ssm-read-policy.json
```

### 2.2. `leadpulseTaskRole` (permissão da aplicação para gravar auditoria no S3)

Crie `s3-audit-policy.json` substituindo `S3_BUCKET` pelo nome do seu bucket (ex.: `leadpulse-audit-123456789012`):
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:PutObject"],
      "Resource": "arn:aws:s3:::S3_BUCKET/*"
    }
  ]
}
```
```bash
aws iam create-role \
  --role-name leadpulseTaskRole \
  --assume-role-policy-document file://ecs-trust.json

aws iam put-role-policy \
  --role-name leadpulseTaskRole \
  --policy-name LeadPulseS3AuditWrite \
  --policy-document file://s3-audit-policy.json
```

### 2.3. Usuário para GitHub Actions (`github-actions-leadpulse`)

Crie o usuário de deploy com permissões restritas apenas a ECR + ECS (`ecs:RegisterTaskDefinition`, `ecs:DescribeTaskDefinition`, `ecs:UpdateService`, `ecs:DescribeServices` e `iam:PassRole` apenas para as 2 roles acima).

Crie `github-actions-ecs-policy.json` substituindo `ACCOUNT_ID` pelo seu `AWS_ACCOUNT_ID`:
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ecs:RegisterTaskDefinition",
        "ecs:DescribeTaskDefinition"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "ecs:UpdateService",
        "ecs:DescribeServices"
      ],
      "Resource": "arn:aws:ecs:us-east-1:ACCOUNT_ID:service/leadpulse-mcp-cluster/leadpulse-mcp-service"
    },
    {
      "Effect": "Allow",
      "Action": ["iam:PassRole"],
      "Resource": [
        "arn:aws:iam::ACCOUNT_ID:role/ecsTaskExecutionRole",
        "arn:aws:iam::ACCOUNT_ID:role/leadpulseTaskRole"
      ],
      "Condition": {
        "StringEquals": {
          "iam:PassedToService": "ecs-tasks.amazonaws.com"
        }
      }
    }
  ]
}
```

```bash
aws iam create-user --user-name github-actions-leadpulse
aws iam attach-user-policy --user-name github-actions-leadpulse --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryPowerUser
aws iam put-user-policy \
  --user-name github-actions-leadpulse \
  --policy-name LeadPulseECSDeploy \
  --policy-document file://github-actions-ecs-policy.json
aws iam create-access-key --user-name github-actions-leadpulse
```

> **Dica de produção:** Guarde o `AccessKeyId` e o `SecretAccessKey` exibidos uma única vez para colocar nos GitHub Secrets no Passo 5. Em ambientes corporativos, prefira **GitHub OIDC** em vez de chaves estáticas.

---

## Passo 3: Guardar segredos no AWS SSM Parameter Store

Nenhum segredo fica em código ou no `infra/ecs-task-definition.json`. Salve os 4 parâmetros como `SecureString`:

```bash
aws ssm put-parameter --region us-east-1 --name "/leadpulse/DATABASE_URL" \
  --type SecureString --value "postgresql+psycopg://USUARIO:SENHA@HOST:5432/BANCO?sslmode=require"

aws ssm put-parameter --region us-east-1 --name "/leadpulse/WEBHOOK_SECRET" \
  --type SecureString --value "gere-uma-chave-forte-aleatoria-aqui"

aws ssm put-parameter --region us-east-1 --name "/leadpulse/GEMINI_API_KEY" \
  --type SecureString --value "sua-chave-gemini-api"

aws ssm put-parameter --region us-east-1 --name "/leadpulse/AWS_S3_BUCKET" \
  --type SecureString --value "leadpulse-audit-SEU_ACCOUNT_ID"
```

---

## Passo 4: Criar S3, CloudWatch Logs, ECR, Cluster e Service ECS Fargate

### 4.1. Bucket S3, CloudWatch Log Group e Repositório ECR

```bash
aws s3api create-bucket --bucket "leadpulse-audit-${AWS_ACCOUNT_ID}" --region us-east-1

aws logs create-log-group --log-group-name /ecs/leadpulse-mcp --region us-east-1
aws logs put-retention-policy --log-group-name /ecs/leadpulse-mcp --retention-in-days 7 --region us-east-1

aws ecr create-repository --repository-name leadpulse-mcp --region us-east-1
```

### 4.2. Cluster ECS e Rede (VPC Default + Security Group na porta 8000)

```bash
aws ecs create-cluster --cluster-name leadpulse-mcp-cluster --region us-east-1

VPC_ID=$(aws ec2 describe-vpcs --filters "Name=isDefault,Values=true" --query "Vpcs[0].VpcId" --output text)
SUBNETS=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$VPC_ID" --query "Subnets[0:2].SubnetId" --output text | tr '\t' ',')

SG_ID=$(aws ec2 create-security-group \
  --group-name leadpulse-mcp-sg \
  --description "Allow HTTP 8000 to LeadPulse MCP Fargate" \
  --vpc-id "$VPC_ID" \
  --query "GroupId" --output text)
```

> **Aviso de segurança (HTTP sem TLS):** Como a tarefa Fargate expõe a porta `8000` em HTTP puro (sem ALB/TLS neste setup enxuto de portfólio) e os endpoints de leitura `/leads` e `/rag/search` não exigem token de sessão, restrinja o `--cidr` abaixo ao seu próprio IP público (`<SEU_IP>/32`, consultável via `curl -s https://checkip.amazonaws.com`) durante testes manuais em vez de deixar `0.0.0.0/0` aberto. Em produção real, coloque um Application Load Balancer com HTTPS/TLS ou VPN na frente do serviço.

```bash
aws ec2 authorize-security-group-ingress \
  --group-id "$SG_ID" \
  --protocol tcp \
  --port 8000 \
  --cidr "<SEU_IP>/32"
```

### 4.3. Registrar Task Definition inicial e criar o ECS Service (iniciando em 0 para não gastar)

Substitua `ACCOUNT_ID` em `infra/ecs-task-definition.json` numa cópia temporária para o primeiro registro, envie uma primeira imagem (ou deixe o GitHub Actions no Passo 5 subir a imagem e atualizar o serviço) e crie o serviço com `--desired-count 0`:

```bash
sed "s/ACCOUNT_ID/${AWS_ACCOUNT_ID}/g" infra/ecs-task-definition.json > /tmp/task-def.json
aws ecs register-task-definition --cli-input-json file:///tmp/task-def.json --region us-east-1

aws ecs create-service \
  --cluster leadpulse-mcp-cluster \
  --service-name leadpulse-mcp-service \
  --task-definition leadpulse-mcp-task \
  --desired-count 0 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[$SUBNETS],securityGroups=[$SG_ID],assignPublicIp=ENABLED}" \
  --region us-east-1
```

*(Nota: se você criar o serviço antes do primeiro push no ECR, use `--desired-count 0`. Depois que o GitHub Actions publicar a primeira imagem no ECR, basta subir para `--desired-count 1` no Passo 5.)*

---

## Passo 5: Configurar GitHub Secrets, Deploy Automático e Escala Horizontal

No GitHub do seu repositório (`Settings → Secrets and variables → Actions → New repository secret`), adicione os **3 secrets**:

| Secret Name | Valor |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | Access Key do usuário `github-actions-leadpulse` |
| `AWS_SECRET_ACCESS_KEY` | Secret Key do usuário `github-actions-leadpulse` |
| `AWS_ACCOUNT_ID` | Seu ID de conta AWS com 12 dígitos |

Ao fazer `git push origin main`:
1. O job `test-and-evals` roda `ruff check .` e `pytest tests/ evals/ -v` com `pgvector/pgvector:pg16`.
2. Se tudo passar, o job `deploy-ecs` constrói a imagem Docker, faz push para o ECR e atualiza o ECS Service (`wait-for-service-stability: true`).

### Subir para produção, popular o RAG e testar `/health`, Webhook, CloudWatch e Escala (`desired-count 2`)

1. Ligar **1 tarefa** no ECS (o startup da API executa `init_db()` para criar as tabelas vazias no Neon/Supabase):
   ```bash
   aws ecs update-service --cluster leadpulse-mcp-cluster --service leadpulse-mcp-service --desired-count 1 --region us-east-1
   ```
2. **Popular a base vetorial do Hybrid RAG (obrigatório na primeira subida):** o `init_db()` cria apenas as tabelas vazias (`leads`, `webhook_events`, `knowledge_chunks`). Execute `scripts/ingest_kb.py` uma única vez apontando para a `DATABASE_URL` do Neon/Supabase com `EMBEDDING_PROVIDER=gemini` para gerar os **17 chunks** de políticas em `knowledge_chunks` com embeddings reais de 768 dimensões do Gemini:
   ```bash
   docker compose run --rm \
     -e DATABASE_URL="postgresql+psycopg://USUARIO:SENHA@HOST:5432/BANCO?sslmode=require" \
     -e EMBEDDING_PROVIDER=gemini \
     -e GEMINI_API_KEY="SUA_CHAVE_GEMINI" \
     api python scripts/ingest_kb.py
   ```
3. Descobrir o IP público da tarefa rodando no Console do **ECS → Cluster `leadpulse-mcp-cluster` → Service → Tasks → Network** (ou via CLI) e testar:
   ```bash
   curl http://SEU_IP_PUBLICO:8000/health
   python scripts/simulate_webhook.py --url http://SEU_IP_PUBLICO:8000/webhooks/crm --secret "SEU_WEBHOOK_SECRET" --scenario enterprise
   ```
4. Conferir os **logs estruturados em JSON** no Console da AWS em **CloudWatch → Log groups → `/ecs/leadpulse-mcp`** e os arquivos gravados no bucket **S3**.
5. **Demonstrar escala horizontal (2 containers em paralelo):**
   ```bash
   aws ecs update-service --cluster leadpulse-mcp-cluster --service leadpulse-mcp-service --desired-count 2 --region us-east-1
   ```
   Acompanhe na aba **Tasks** do ECS as 2 tasks ficando `RUNNING` e `HEALTHY`.

---

## Passo 6 (Regra de Ouro de Custo Zero): Pausar para US$ 0,00

Assim que terminar seus testes ou gravação de prints para o README/LinkedIn, desligue todas as tasks com **1 comando**:

```bash
aws ecs update-service --cluster leadpulse-mcp-cluster --service leadpulse-mcp-service --desired-count 0 --region us-east-1
```

- Com `--desired-count 0`, **não há cobrança de compute no ECS Fargate** (vCPU e RAM ficam em zero).
- Quando precisar demonstrar o sistema ao vivo em uma entrevista técnica, religue em ~2 minutos rodando:

```bash
aws ecs update-service --cluster leadpulse-mcp-cluster --service leadpulse-mcp-service --desired-count 1 --region us-east-1
```
