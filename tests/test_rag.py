from pathlib import Path

from google.genai import types

from app.db.rag import (
    DeterministicHashEmbeddingProvider,
    GeminiEmbeddingProvider,
    chunk_text,
    fuse_rrf,
    hybrid_search_rag,
    ingest_directory,
)


def test_chunk_text_splits_long_document_with_overlap():
    text = ("Paragrafo corporativo importante sobre SLA Enterprise. " * 25).strip()
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) >= 3
    assert all(len(c) <= 320 for c in chunks)
    # Overlap check: end of chunk 0 shares tokens with start of chunk 1
    assert chunks[0][-30:] in chunks[1]


def test_fuse_rrf_prioritizes_documents_ranked_high_in_both_sources():
    fused = fuse_rrf(
        vector_ids=["doc-a", "doc-b", "doc-c"],
        fts_ids=["doc-b", "doc-d", "doc-a"],
        k=60,
    )
    ranked_ids = [item[0] for item in fused]
    assert ranked_ids[0] in {"doc-a", "doc-b"}
    assert set(ranked_ids[:2]) == {"doc-a", "doc-b"}


def test_ingest_directory_is_idempotent_and_hybrid_search_retrieves_expected_policy(db_session):
    embedder = DeterministicHashEmbeddingProvider()
    kb_dir = Path("knowledge_base")

    first_count = ingest_directory(db_session, kb_dir, embedder)
    second_count = ingest_directory(db_session, kb_dir, embedder)
    assert first_count >= 12
    assert second_count == first_count

    results = hybrid_search_rag(
        db_session, "conformidade LGPD criptografia SSO SAML", embedder, top_k=3
    )
    assert len(results) >= 1
    assert any(chunk.doc_id == "policy-security-lgpd" for chunk in results)

    sla_results = hybrid_search_rag(
        db_session, "SLA-4H incidente critico Enterprise", embedder, top_k=3
    )
    assert any(
        chunk.doc_id in {"policy-sla-enterprise", "policy-support-tiers"}
        for chunk in sla_results
    )


def test_rag_search_http_endpoint(client, db_session):
    embedder = DeterministicHashEmbeddingProvider()
    ingest_directory(db_session, Path("knowledge_base"), embedder)

    resp = client.post("/rag/search", json={"query": "desconto contrato anual", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "desconto contrato anual"
    assert body["count"] == len(body["results"])
    items = body["results"]
    assert len(items) >= 1
    assert any(item["doc_id"] == "policy-pricing-discounts" for item in items)


def test_rag_search_validates_bounds_and_handles_hyphenated_codes(client, db_session):
    embedder = DeterministicHashEmbeddingProvider()
    ingest_directory(db_session, Path("knowledge_base"), embedder)

    # Validation bounds
    bad_top_k = client.post("/rag/search", json={"query": "SLA Enterprise", "top_k": 99})
    assert bad_top_k.status_code == 422

    short_query = client.post("/rag/search", json={"query": "ab", "top_k": 3})
    assert short_query.status_code == 422

    # Hyphenated codes (e.g. SLA-4H) must not cause tsquery syntax error in OR fallback
    hyphen_resp = client.post(
        "/rag/search",
        json={"query": "SLA-4H xyznotfoundtoken", "top_k": 3},
    )
    assert hyphen_resp.status_code == 200
    items = hyphen_resp.json()["results"]
    assert len(items) >= 1
    assert any(
        item["doc_id"] in {"policy-sla-enterprise", "policy-support-tiers"}
        for item in items
    )


def test_rag_search_handles_unicode_math_operators_and_whitespace_strip(client, db_session):
    embedder = DeterministicHashEmbeddingProvider()
    ingest_directory(db_session, Path("knowledge_base"), embedder)

    # × (U+00D7) and ÷ (U+00F7) must not leak into FTS OR-fallback tsquery
    math_resp = client.post(
        "/rag/search",
        json={"query": "10×20 xyznotfound", "top_k": 3},
    )
    assert math_resp.status_code == 200

    # Whitespace-only query must be stripped and rejected with 422
    blank_resp = client.post("/rag/search", json={"query": "   ", "top_k": 3})
    assert blank_resp.status_code == 422


def test_gemini_embedding_provider_configures_http_timeout(monkeypatch):
    captured: dict[str, object] = {}

    class _DummyClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("app.db.rag.genai.Client", _DummyClient)
    GeminiEmbeddingProvider(api_key="test-key", model="gemini-embedding-001")

    assert captured["api_key"] == "test-key"
    assert captured["http_options"] == types.HttpOptions(timeout=15_000)
