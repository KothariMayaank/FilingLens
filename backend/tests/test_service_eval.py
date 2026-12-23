import json

import pytest

from filinglens.answer import ExtractiveGenerator, LLMGenerator
from filinglens.config import Settings
from filinglens.evaluation import (
    GRIDS, EvalQuestion, PipelineConfig, aggregate, evaluate_config, load_questions, render_markdown, run_grid, write_report,
)
from filinglens.llm import Completion
from filinglens.retrieval import Retriever
from filinglens.service import FilingsService, RateLimiter, estimate_cost

from .conftest import DEMO_CORPUS, DEMO_QUESTIONS


class FakeLLM:
    model = "fake-llm"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def complete(self, system, prompt, max_tokens):
        self.prompts.append(prompt)
        return Completion(self.reply, 1500, 40, self.model)


def _service(store, embedder, generator, **overrides):
    settings = Settings(price_input_per_mtok=1.0, price_output_per_mtok=5.0, **overrides)
    return FilingsService(store, embedder, Retriever(store, embedder), generator, settings)


def test_rate_limiter_allows_bursts_then_refills():
    now = [0.0]
    limiter = RateLimiter(3, clock=lambda: now[0])
    assert [limiter.allow("ip") for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("other-ip")
    now[0] += 20  # 3 per minute = one token every 20 s
    assert limiter.allow("ip") and not limiter.allow("ip")
    assert RateLimiter(0).allow("anyone")


def test_estimate_cost_is_unknown_without_prices():
    assert estimate_cost(1_000_000, 100_000, 1.0, 5.0) == pytest.approx(1.5)
    assert estimate_cost(10, 10, None, 5.0) is None


def test_ask_auto_filters_company_logs_and_costs(demo_store, embedder):
    llm = FakeLLM("The board recommended a final dividend of Rs 4.5 per share for FY25 [1].")
    service = _service(demo_store, embedder, LLMGenerator(llm))
    answer = service.ask("What final dividend did Kaveri Textiles recommend for FY25?", client="1.2.3.4")
    assert answer.company_filter == "KAVTEX"
    assert all(h.chunk.company == "KAVTEX" for h in answer.retrieved)
    assert not answer.refused and answer.citations[0].company == "KAVTEX"
    assert answer.usage.cost_usd == pytest.approx(1500 / 1e6 + 40 * 5 / 1e6)
    assert "Question: What final dividend" in llm.prompts[0]
    logged = demo_store.query_log[-1]
    assert logged["client"] == "1.2.3.4" and logged["n_citations"] == 1 and logged["refused"] is False


def test_ask_refuses_when_model_says_insufficient(demo_store, embedder):
    service = _service(demo_store, embedder, LLMGenerator(FakeLLM("INSUFFICIENT_EVIDENCE")))
    answer = service.ask("How many patents does Deccan Software hold?")
    assert answer.refused and answer.refusal_reason == "insufficient_evidence" and answer.citations == []
    data = answer.to_dict(include_retrieved=True)
    assert json.dumps(data) and data["retrieved"]


def test_ask_on_empty_index_refuses_without_calling_the_model(embedder):
    from filinglens.store import MemoryStore

    llm = FakeLLM("should not be called [1]")
    answer = _service(MemoryStore(), embedder, LLMGenerator(llm)).ask("What was revenue?")
    assert answer.refused and answer.refusal_reason == "no_relevant_documents" and llm.prompts == []


def test_question_file_validation(tmp_path):
    bad = tmp_path / "q.jsonl"
    bad.write_text(json.dumps({"id": "1", "question": "x?", "answerable": True}) + "\n")
    with pytest.raises(ValueError, match="no evidence"):
        load_questions(bad)
    dup = tmp_path / "d.jsonl"
    row = json.dumps({"id": "1", "question": "x?", "answerable": False})
    dup.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(dup)


def test_aggregate_metrics_by_hand():
    rows = [
        {"answerable": True, "recall": 1.0, "hit": 1.0, "rr": 1.0, "refused": False, "correct": True, "false_refusal": False,
         "unsupported": False, "citation_precision": 1.0},
        {"answerable": True, "recall": 0.5, "hit": 1.0, "rr": 0.5, "refused": True, "correct": False, "false_refusal": True,
         "unsupported": False, "citation_precision": None},
        {"answerable": False, "refused": False, "correct": False, "correct_refusal": False, "unsupported": True,
         "citation_precision": 0.0},
    ]
    s = aggregate(rows)
    assert (s["recall_at_k"], s["mrr"], s["answer_accuracy"]) == (0.75, 0.75, 0.5)
    assert (s["false_refusal_rate"], s["correct_refusal_rate"]) == (0.5, 0.0)
    assert s["unsupported_answer_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["citation_precision"] == 0.5


def test_demo_eval_end_to_end(embedder, tmp_path):
    """Regression gate: the offline pipeline must keep finding the evidence in the demo corpus."""
    questions = load_questions(DEMO_QUESTIONS)
    assert len(questions) >= 50 and any(not q.answerable for q in questions)
    summaries, rows = run_grid(questions, DEMO_CORPUS, embedder, GRIDS["quick"](), ExtractiveGenerator(), progress=lambda _: None)
    by_name = {s["config"]: s for s in summaries}
    assert set(by_name) == {"bm25-c250-hdr", "vector-c250-hdr", "hybrid-c250-hdr"}
    hybrid = by_name["hybrid-c250-hdr"]
    assert hybrid["recall_at_k"] >= 0.9
    assert hybrid["answer_accuracy"] >= 0.8
    assert hybrid["correct_refusal_rate"] >= 0.7
    out = write_report(tmp_path, summaries, rows, "demo corpus")
    assert "| Config |" in (out / "summary.md").read_text()
    assert (out / "hybrid-c250-hdr.csv").exists() and (out / "failures.md").exists()


def test_context_headers_are_measurably_useful_on_demo_corpus(demo_store, embedder):
    questions = load_questions(DEMO_QUESTIONS)
    with_headers, _ = evaluate_config(questions, demo_store, embedder, PipelineConfig("h", mode="bm25"))
    assert with_headers["mrr"] >= 0.9
    assert "Recall@k" in render_markdown([with_headers])


def test_unanswerable_questions_count_answering_as_unsupported():
    from filinglens.evaluation.metrics import score_answer
    from filinglens.models import Answer, Usage

    q = EvalQuestion("u1", "What is the CEO's salary?", answerable=False)
    answered = Answer(q.question, "Rs 5 crore [1].", [], False, None, None, "m", 0, Usage())
    assert score_answer(answered, q)["unsupported"] and not score_answer(answered, q)["correct"]


def test_eval_on_a_saved_index_with_aliases(demo_store, embedder):
    questions = load_questions(DEMO_QUESTIONS)[:10]
    summaries, rows = run_grid(questions, None, embedder, GRIDS["modes"](), None, progress=lambda _: None,
                               prebuilt=demo_store, aliases={"KAVTEX": ["KTL"]})
    assert {s["config"] for s in summaries} == {f"{m}-k{k}" for m in ("bm25", "vector", "hybrid") for k in (3, 6, 10)}
    by = {s["config"]: s for s in summaries}
    assert by["hybrid-k10"]["recall_at_k"] >= by["hybrid-k3"]["recall_at_k"]
    assert "| k |" in render_markdown(summaries)
