"""LLM and BSE clients, tested against recorded payloads with a fake HTTP session."""

import json
from datetime import date
from pathlib import Path

import pytest

from filinglens.ingest.bse import BSEClient, classify, ingest_bse, is_relevant, parse_announcements
from filinglens.llm import AnthropicLLM, LLMError, OpenAICompatibleLLM
from filinglens.store import MemoryStore

from .conftest import DEMO_CORPUS

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "bse_announcements.json").read_text())


class FakeResponse:
    def __init__(self, status_code=200, payload=None, content=b""):
        self.status_code = status_code
        self._payload = payload
        self.content = content
        self.text = json.dumps(payload) if payload is not None else content.decode(errors="ignore")

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}

    def _next(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        response = self.responses.pop(0)
        return response(url) if callable(response) else response

    def post(self, url, **kwargs):
        return self._next("POST", url, **kwargs)

    def get(self, url, **kwargs):
        return self._next("GET", url, **kwargs)


def test_anthropic_request_and_response_parsing():
    session = FakeSession([FakeResponse(payload={
        "model": "claude-test", "content": [{"type": "text", "text": "Revenue was Rs 5 crore [1]."}],
        "usage": {"input_tokens": 1200, "output_tokens": 18},
    })])
    llm = AnthropicLLM("sk-test", "claude-test", session=session)
    result = llm.complete("system rules", "prompt", 300)
    assert (result.text, result.input_tokens, result.output_tokens) == ("Revenue was Rs 5 crore [1].", 1200, 18)
    method, url, kwargs = session.calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert kwargs["headers"]["x-api-key"] == "sk-test"
    assert kwargs["json"]["system"] == "system rules" and kwargs["json"]["max_tokens"] == 300


def test_openai_compatible_request_and_response_parsing():
    session = FakeSession([FakeResponse(payload={
        "model": "llama-test", "choices": [{"message": {"content": "Answer [2]."}}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 7},
    })])
    llm = OpenAICompatibleLLM("", "llama-test", base_url="http://localhost:11434/v1/", session=session)
    result = llm.complete("sys", "prompt", 100)
    assert (result.text, result.input_tokens, result.output_tokens) == ("Answer [2].", 900, 7)
    _, url, kwargs = session.calls[0]
    assert url == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in kwargs["headers"]  # no key needed for a local Ollama server
    assert kwargs["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_llm_retries_rate_limits_then_raises_on_client_errors(monkeypatch):
    monkeypatch.setattr("filinglens.llm.time.sleep", lambda s: None)
    ok = FakeResponse(payload={"content": [{"type": "text", "text": "ok [1]"}], "usage": {}})
    session = FakeSession([FakeResponse(429, {"error": "slow down"}), ok])
    assert AnthropicLLM("k", "m", session=session).complete("s", "p", 10).text == "ok [1]"
    with pytest.raises(LLMError):
        AnthropicLLM("k", "m", session=FakeSession([FakeResponse(400, {"error": "bad"})])).complete("s", "p", 10)


def test_llm_config_errors():
    with pytest.raises(ValueError):
        AnthropicLLM("", "m", session=FakeSession([]))
    with pytest.raises(ValueError):
        OpenAICompatibleLLM("k", "", session=FakeSession([]))


def test_parse_bse_announcements():
    items = parse_announcements(FIXTURE)
    assert len(items) == 3  # the row without a PDF attachment is dropped
    first = items[0]
    assert first.scrip_code == "500209" and first.filed_on == "2025-10-16"
    assert items[2].filed_on == "2025-10-16"  # dd/mm/yyyy format also parsed
    assert [is_relevant(a) for a in items] == [True, False, True]
    assert [classify(a) for a in items] == ["results", "announcement", "investor_presentation"]
    assert parse_announcements({}) == []


def test_ingest_bse_downloads_relevant_pdfs_and_reports_failures(embedder):
    pdf_bytes = (DEMO_CORPUS / "DSSL" / "DSSL_Q2FY26_results.pdf").read_bytes()

    def attachment(url):
        if "6f7e1c2a" in url:
            return FakeResponse(content=pdf_bytes)
        return FakeResponse(404, content=b"not found")

    session = FakeSession([
        FakeResponse(payload=FIXTURE),       # page 1 of the listing
        FakeResponse(payload={"Table": []}),  # page 2: empty, stop
        attachment,                            # results PDF from AttachLive
        attachment, attachment,                # presentation: AttachLive and AttachHis both 404
    ])
    client = BSEClient(session=session, delay_s=0)
    store = MemoryStore()
    results = ingest_bse(store, embedder, [{"symbol": "INFY", "name": "Infosys Ltd", "bse_code": "500209"}], client=client)
    assert [r.status for r in results] == ["added", "failed"]
    doc = store.list_documents()[0]
    assert doc.company == "INFY" and doc.doc_type == "results" and doc.filed_on == "2025-10-16"
    assert doc.source_url.endswith("/AttachLive/6f7e1c2a-results.pdf")
    listing = session.calls[0]
    assert listing[2]["params"]["strScrip"] == "500209"
    assert listing[2]["params"]["strToDate"] == date.today().strftime("%Y%m%d")


def test_network_errors_are_retried_then_succeed(embedder, tmp_path):
    pdf_bytes = (DEMO_CORPUS / "DSSL" / "DSSL_Q2FY26_results.pdf").read_bytes()

    def drop(_url):
        raise ConnectionError("Wi-Fi dropped")

    session = FakeSession([
        drop,                                   # listing fails once...
        FakeResponse(payload=FIXTURE),          # ...then works
        FakeResponse(payload={"Table": []}),
        FakeResponse(503, content=b"busy"),     # download: server busy once
        FakeResponse(content=pdf_bytes),
        FakeResponse(404, content=b""), FakeResponse(404, content=b""),
    ])
    client = BSEClient(session=session, delay_s=0, retry_wait_s=0)
    store = MemoryStore()
    company = {"symbol": "INFY", "name": "Infosys Ltd", "bse_code": "500209"}
    results = ingest_bse(store, embedder, [company], client=client, save_dir=tmp_path)
    assert [r.status for r in results] == ["added", "failed"]

    saved = tmp_path / "INFY" / "6f7e1c2a-results.pdf"
    assert saved.read_bytes() == pdf_bytes
    sidecar = json.loads(saved.with_suffix(".json").read_text())
    assert sidecar["doc_type"] == "results" and sidecar["source_url"].endswith("6f7e1c2a-results.pdf")
    assert json.loads((tmp_path / "INFY" / "company.json").read_text()) == {"name": "Infosys Ltd"}

    # A second run reuses the saved PDF instead of downloading it again.
    session2 = FakeSession([FakeResponse(payload=FIXTURE), FakeResponse(payload={"Table": []}),
                            FakeResponse(404, content=b""), FakeResponse(404, content=b"")])
    again = ingest_bse(store, embedder, [company], client=BSEClient(session=session2, delay_s=0, retry_wait_s=0),
                       save_dir=tmp_path)
    assert [r.status for r in again] == ["skipped", "failed"]
    assert not any("6f7e1c2a" in call[1] for call in session2.calls)


def test_retrying_gives_up_and_does_not_retry_client_errors():
    from filinglens.ingest.bse import _retrying

    calls = []

    def always_down():
        calls.append(1)
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        _retrying(always_down, attempts=3, sleep=lambda s: None)
    assert len(calls) == 3
    assert _retrying(lambda: FakeResponse(404), sleep=lambda s: None).status_code == 404
