import hashlib
import math
import re
import uuid
from pathlib import Path
from typing import Protocol

from google import genai
from google.genai import types
from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.ai.schemas import RetrievedChunk
from app.config import get_settings
from app.db.models import KnowledgeChunk

EMBEDDING_DIM = 768
_TOKEN_RE = re.compile(r"[a-zA-Z0-9À-ÖØ-öø-ÿ\-]{2,}")
# Strip hyphens and tsquery operators so inputs like "SLA-4H" never cause a syntax error.
_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9À-ÖØ-öø-ÿ]{2,}")


class EmbeddingProvider(Protocol):
    def embed(self, content: str) -> list[float]: ...


class DeterministicHashEmbeddingProvider:
    """Offline deterministic 768-dim token-bag hash embedder for CI/local testing."""

    def embed(self, content: str) -> list[float]:
        vec = [0.0] * EMBEDDING_DIM
        tokens = _TOKEN_RE.findall(content.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class GeminiEmbeddingProvider:
    """Google Gemini embedding provider targeting 768-dim vectors."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        timeout_ms: int = 15_000,
    ):
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self.model = model

    def embed(self, content: str) -> list[float]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=content,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
        )
        return list(response.embeddings[0].values)


def get_embedding_provider() -> EmbeddingProvider:
    settings = get_settings()
    if settings.embedding_provider == "gemini" and settings.gemini_api_key:
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embedding_model,
        )
    return DeterministicHashEmbeddingProvider()


def chunk_text(content: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping whitespace-normalized chunks."""
    normalized = " ".join(content.split())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        chunks.append(normalized[start:end].strip())
        if end >= len(normalized):
            break
        start += step
    return chunks


def fuse_rrf(
    vector_ids: list[str],
    fts_ids: list[str],
    k: int = 60,
) -> list[tuple[str, float, int | None, int | None]]:
    """Fuse vector and full-text ranked IDs with Reciprocal Rank Fusion."""
    vec_rank = {item_id: rank for rank, item_id in enumerate(vector_ids, start=1)}
    fts_rank = {item_id: rank for rank, item_id in enumerate(fts_ids, start=1)}
    all_ids = set(vec_rank) | set(fts_rank)

    scored: list[tuple[str, float, int | None, int | None]] = []
    for item_id in all_ids:
        v_r = vec_rank.get(item_id)
        f_r = fts_rank.get(item_id)
        score = (1.0 / (k + v_r) if v_r else 0.0) + (1.0 / (k + f_r) if f_r else 0.0)
        scored.append((item_id, score, v_r, f_r))

    scored.sort(key=lambda row: (-row[1], row[0]))
    return scored


def ingest_directory(db: Session, kb_dir: Path, embedder: EmbeddingProvider) -> int:
    """Idempotently ingest Markdown documents from kb_dir into knowledge_chunks."""
    total = 0
    for md_file in sorted(kb_dir.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        lines = raw.splitlines()
        title = lines[0].lstrip("#").strip() if lines[0].startswith("#") else md_file.stem
        doc_id = md_file.stem
        chunks = chunk_text(raw)
        for idx, chunk in enumerate(chunks):
            embedding = embedder.embed(f"{title}\n{chunk}")
            stmt = (
                pg_insert(KnowledgeChunk)
                .values(
                    doc_id=doc_id,
                    title=title,
                    chunk_index=idx,
                    content=chunk,
                    embedding=embedding,
                )
                .on_conflict_do_update(
                    constraint="uq_knowledge_chunks_doc_chunk",
                    set_={"title": title, "content": chunk, "embedding": embedding},
                )
            )
            db.execute(stmt)
            total += 1
        db.execute(
            delete(KnowledgeChunk).where(
                KnowledgeChunk.doc_id == doc_id,
                KnowledgeChunk.chunk_index >= len(chunks),
            )
        )
    db.commit()
    return total


def hybrid_search_rag(
    db: Session,
    query: str,
    embedder: EmbeddingProvider,
    top_k: int = 4,
    candidate_limit: int = 10,
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks combining pgvector cosine distance and PostgreSQL FTS via RRF."""
    query_vec = embedder.embed(query)
    vec_rows = db.scalars(
        select(KnowledgeChunk)
        .order_by(KnowledgeChunk.embedding.cosine_distance(query_vec))
        .limit(candidate_limit)
    ).all()

    fts_sql = text(
        """
        SELECT id
        FROM knowledge_chunks
        WHERE search_vector @@ websearch_to_tsquery('simple', :query)
        ORDER BY ts_rank(search_vector, websearch_to_tsquery('simple', :query)) DESC
        LIMIT :limit
        """
    )
    fts_ids_raw = [
        str(row[0])
        for row in db.execute(fts_sql, {"query": query, "limit": candidate_limit}).fetchall()
    ]

    # Fallback OR-query when strict AND websearch finds zero rows (e.g. mixed keywords)
    if not fts_ids_raw:
        tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(query.lower())))
        if tokens:
            or_query = " | ".join(tokens[:12])
            fts_or_sql = text(
                """
                SELECT id
                FROM knowledge_chunks
                WHERE search_vector @@ to_tsquery('simple', :or_query)
                ORDER BY ts_rank(search_vector, to_tsquery('simple', :or_query)) DESC
                LIMIT :limit
                """
            )
            fts_ids_raw = [
                str(row[0])
                for row in db.execute(
                    fts_or_sql, {"or_query": or_query, "limit": candidate_limit}
                ).fetchall()
            ]

    vec_ids = [str(row.id) for row in vec_rows]
    fused = fuse_rrf(vec_ids, fts_ids_raw)[:top_k]

    by_id = {str(row.id): row for row in vec_rows}
    missing_ids = [uuid.UUID(item_id) for item_id, *_ in fused if item_id not in by_id]
    if missing_ids:
        extra_rows = db.scalars(
            select(KnowledgeChunk).where(KnowledgeChunk.id.in_(missing_ids))
        ).all()
        for row in extra_rows:
            by_id[str(row.id)] = row

    results: list[RetrievedChunk] = []
    for item_id, rrf_score, v_r, f_r in fused:
        chunk = by_id.get(item_id)
        if chunk is None:
            continue
        results.append(
            RetrievedChunk(
                doc_id=chunk.doc_id,
                title=chunk.title,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                rrf_score=round(rrf_score, 6),
                vector_rank=v_r,
                fts_rank=f_r,
            )
        )
    return results
