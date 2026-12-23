"""HTTP layer. Needs fastapi and httpx (requirements-dev.txt)."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from .conftest import DEMO_CORPUS  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    from filinglens import api
    from filinglens.cli import main

    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("EMBEDDER", "hashing")
    assert main(["ingest-folder", str(DEMO_CORPUS)]) == 0
    for cached in (api.get_settings, api.get_service, api.get_limiter):
        cached.cache_clear()
    yield TestClient(api.app)
    for cached in (api.get_settings, api.get_service, api.get_limiter):
        cached.cache_clear()


def test_health_stats_companies_documents(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/stats").json()["documents"] == 9
    symbols = [c["symbol"] for c in client.get("/api/companies").json()]
    assert symbols == ["DSSL", "KAVTEX", "MALPOW"]
    assert len(client.get("/api/documents", params={"company": "DSSL"}).json()) == 3


def test_ask_returns_cited_answer(client):
    response = client.post("/api/ask", json={"question": "Who are the statutory auditors of Kaveri Textiles?"})
    assert response.status_code == 200
    body = response.json()
    assert not body["refused"] and body["company_filter"] == "KAVTEX"
    assert "Bhat Kulkarni" in body["answer"]
    assert body["citations"][0]["page"] == 6 and "[1]" in body["answer"]


def test_validation_and_rate_limit(client):
    # The limit is 3 per minute and rejected requests count too, so spam with bad input is limited as well.
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422
    codes = [client.post("/api/ask", json={"question": "What was Malnad Power's EBITDA margin in Q2 FY26?"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]


def test_search_endpoint_exposes_retrieval(client):
    hits = client.get("/api/search", params={"q": "scope 1 and 2 emissions", "company": "MALPOW"}).json()
    assert hits and hits[0]["company"] == "MALPOW" and hits[0]["page"] == 5
