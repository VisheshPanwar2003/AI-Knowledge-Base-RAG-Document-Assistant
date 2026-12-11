from fastapi.testclient import TestClient
from app.core.config import settings
from app.main import app
from app.services.chunker import chunk_pages
from app.services.parser import parse_document

client = TestClient(app)
AUTH_HEADERS = {"X-Internal-API-Key": settings.internal_api_key}


def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_rejects_missing_api_key():
    res = client.post(
        "/api/v1/query",
        json={"kb_id": "kb1", "allowed_doc_ids": ["doc1"], "question": "Hello?"},
    )
    assert res.status_code == 422 or res.status_code == 401


def test_parser_and_chunker_txt():
    sample = ("Paragraph one about JWT authentication.\n\n" * 40).encode("utf-8")
    pages = parse_document(sample, "notes.txt")
    assert len(pages) == 1
    chunks = chunk_pages(pages, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert chunks[0].chunk_index == 0


def test_empty_allowed_docs_returns_ungrounded_fallback():
    res = client.post(
        "/api/v1/query",
        headers=AUTH_HEADERS,
        json={
            "kb_id": "kb_test",
            "allowed_doc_ids": [],
            "question": "What is the secret launch code?",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["grounded"] is False
    assert data["citations"] == []