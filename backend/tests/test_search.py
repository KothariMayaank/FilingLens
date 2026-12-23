import numpy as np
import pytest

from filinglens.bm25 import BM25
from filinglens.embeddings import HashingEmbedder
from filinglens.retrieval import RetrievalConfig, Retriever, detect_company, reciprocal_rank_fusion
from filinglens.text import tokenize


def test_bm25_ranks_the_matching_document_first():
    index = BM25()
    for text in ["dividend per share recommended", "revenue grew in the quarter", "auditor appointment"]:
        index.add(tokenize(text))
    scores = index.scores(tokenize("what dividend was recommended"))
    assert int(np.argmax(scores)) == 0
    assert scores[2] == 0


def test_bm25_rare_terms_weigh_more():
    index = BM25()
    for text in ["revenue revenue", "revenue", "revenue buyback"]:
        index.add(tokenize(text))
    assert index.idf("buyback") > index.idf("revenue")


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a = e.embed_documents(["EBITDA margin for Q2", "auditor of the company"])
    assert np.allclose(a, e.embed_documents(["EBITDA margin for Q2", "auditor of the company"]))
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    q = e.embed_query("what was the EBITDA margin")
    assert q @ a[0] > q @ a[1]


def test_rrf_rewards_agreement_between_rankers():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused["a"] == pytest.approx(fused["b"])
    assert fused["a"] > fused["c"] > 0
    assert set(fused) == {"a", "b", "c", "d"}


def test_retriever_modes_and_company_filter(demo_store, embedder):
    retriever = Retriever(demo_store, embedder)
    question = "What final dividend did the board recommend for FY25?"
    for mode in ("bm25", "vector", "hybrid"):
        hits = retriever.retrieve(question, RetrievalConfig(mode=mode, k=5), company="KAVTEX")
        assert hits and all(h.chunk.company == "KAVTEX" for h in hits)
        assert any(h.chunk.page == 6 and "annual_report" in h.chunk.source_name for h in hits)
    hybrid = retriever.retrieve(question, RetrievalConfig(mode="hybrid", k=5))
    assert all(set(h.ranks) <= {"bm25", "vector"} and h.ranks for h in hybrid)


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        RetrievalConfig(mode="magic")


def test_detect_company():
    companies = [
        {"symbol": "INFY", "name": "Infosys Ltd"},
        {"symbol": "TCS", "name": "Tata Consultancy Services Ltd"},
        {"symbol": "TATAMOTORS", "name": "Tata Motors Ltd"},
    ]
    assert detect_company("What was Infosys revenue?", companies) == "INFY"
    assert detect_company("TCS deal wins in Q2", companies) == "TCS"
    assert detect_company("tata consultancy services margin", companies) == "TCS"
    assert detect_company("What did Tata say?", companies) is None  # ambiguous first word
    assert detect_company("Compare Infosys and TCS margins", companies) is None  # comparison: no filter
    assert detect_company("What is the repo rate?", companies) is None
    assert detect_company("Is the stocks outlook good?", companies) is None  # "tcs" inside a word must not match
