from filinglens.answer import ExtractiveGenerator
from filinglens.catalog import detect_intent
from filinglens.config import Settings, load_dotenv
from filinglens.retrieval import Retriever, detect_company
from filinglens.service import FilingsService, load_aliases
from filinglens.text import join_lines


def _service(store, embedder):
    return FilingsService(store, embedder, Retriever(store, embedder), ExtractiveGenerator(), Settings(), {})


def test_detect_intent():
    assert detect_intent("when was the last kaveri textiles filing?").kind == "latest"
    assert detect_intent("What is the latest annual report from TCS?").doc_type == "annual_report"
    assert detect_intent("Which filings do you have for Infosys?").kind == "list"
    assert detect_intent("What was revenue in the latest results?") is None  # asks about content
    assert detect_intent("Who are the statutory auditors?") is None


def test_latest_filing_answered_from_metadata_with_citation(demo_store, embedder):
    answer = _service(demo_store, embedder).ask("when was the last kaveri textiles filing?")
    assert not answer.refused and answer.model == "filing-index"
    assert "Q2 FY26 results press release" in answer.answer and "23 October 2025" in answer.answer
    assert answer.citations[0].source_name == "KAVTEX_Q2FY26_results.pdf" and answer.citations[0].page == 1


def test_list_filings_across_companies(demo_store, embedder):
    answer = _service(demo_store, embedder).ask("List the filings you have")
    assert len(answer.citations) == 5 and "older filings are also indexed" in answer.answer
    assert answer.company_filter is None


def test_aliases_identify_companies(tmp_path):
    companies = [
        {"symbol": "RELIANCE", "name": "Reliance Industries Ltd", "aliases": ["RIL"]},
        {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd", "aliases": ["HDFC"]},
        {"symbol": "M&M", "name": "Mahindra & Mahindra Ltd", "aliases": ["M&M"]},
        {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd", "aliases": ["Kotak"]},
    ]
    assert detect_company("What did RIL report in Q2?", companies) == "RELIANCE"
    assert detect_company("hdfc net interest margin", companies) == "HDFCBANK"
    assert detect_company("M&M tractor volumes", companies) == "M&M"
    assert detect_company("Kotak deposits growth", companies) == "KOTAKBANK"
    path = tmp_path / "companies.json"
    path.write_text('[{"symbol": "RELIANCE", "aliases": ["RIL"]}, {"symbol": "TCS"}]')
    assert load_aliases(str(path)) == {"RELIANCE": ["RIL"], "TCS": []}
    assert load_aliases(str(tmp_path / "missing.json")) == {}


def test_headings_get_a_full_stop_but_wrapped_lines_do_not():
    lines = [
        "Corporate governance",
        "The Board has recommended a final dividend of Rs 4.5 per equity share for FY25, subject to",
        "shareholder approval. The AGM will be held on 12 September 2025 through video conferencing.",
        'He said: "We are pleased."',
        "Outlook remains positive for the full year according to the management team today.",
    ]
    text = join_lines(lines)
    assert text.startswith("Corporate governance. The Board")
    assert "subject to shareholder approval" in text
    assert 'pleased." Outlook' in text


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nFL_TEST_A=from_file\nFL_TEST_B="quoted value"\nexport FL_TEST_C=3\n')
    monkeypatch.setenv("FL_TEST_A", "already_set")
    assert load_dotenv([env]) == [env]
    import os

    assert os.environ["FL_TEST_A"] == "already_set"
    assert os.environ["FL_TEST_B"] == "quoted value" and os.environ["FL_TEST_C"] == "3"
    for key in ("FL_TEST_B", "FL_TEST_C"):
        monkeypatch.setenv(key, "")
