from filinglens.answer import REFUSAL_TOKEN, ExtractiveGenerator, build_prompt, extract_citations, finalize
from filinglens.models import Chunk, Hit


def _hit(n: int, text: str, page: int = 1, company: str = "ACME") -> Hit:
    chunk = Chunk(
        chunk_id=f"doc:p{page}:c{n}", doc_id="doc", page=page, ordinal=n, text=text,
        search_text=f"Acme Ltd ({company}) | Q2 FY26 results | page {page}\n{text}",
        company=company, company_name="Acme Ltd", title="Q2 FY26 results", doc_type="results",
        filed_on="2025-10-20", source_url="https://example.com/q2.pdf", source_name="q2.pdf",
    )
    return Hit(chunk, 1.0 / n)


HITS = [_hit(1, "Revenue was Rs 100 crore."), _hit(2, "Margin was 20 percent.", page=2), _hit(3, "Auditor is X.", page=3)]


def test_extract_citations_handles_common_formats():
    assert extract_citations("A [2]. B [1, 3]. C [3][2]. D [4;1].") == [2, 1, 3, 4]
    assert extract_citations("no citations") == []


def test_finalize_renumbers_in_order_of_use_and_keeps_only_cited_sources():
    result = finalize("Margin was 20 percent [2]. Revenue was Rs 100 crore [1].", HITS)
    assert not result.refused
    assert result.text == "Margin was 20 percent [1]. Revenue was Rs 100 crore [2]."
    assert [(c.number, c.page) for c in result.citations] == [(1, 2), (2, 1)]
    assert result.citations[0].source_url == "https://example.com/q2.pdf"


def test_finalize_strips_citations_to_sources_that_were_never_shown():
    result = finalize("Revenue was Rs 100 crore [1][7]. Margin was 20 percent [9].", HITS)
    assert result.invalid_citations == [7, 9]
    assert "[7]" not in result.text and "[9]" not in result.text
    assert [c.number for c in result.citations] == [1]


def test_uncited_answer_is_refused_in_strict_mode_only():
    assert finalize("Revenue was about Rs 100 crore.", HITS).refusal_reason == "no_valid_citations"
    lenient = finalize("Revenue was about Rs 100 crore.", HITS, strict=False)
    assert not lenient.refused and lenient.citations == []


def test_refusal_token_is_recognised():
    for raw in (REFUSAL_TOKEN, f"{REFUSAL_TOKEN}.", "", "  "):
        assert finalize(raw, HITS).refused


def test_prompt_numbers_sources_with_company_title_and_page():
    prompt = build_prompt("What was revenue?", HITS)
    assert "[1] Acme Ltd (ACME) | Q2 FY26 results, filed 2025-10-20 | page 1\nRevenue was Rs 100 crore." in prompt
    assert prompt.endswith("Question: What was revenue?")


def test_extractive_generator_answers_with_a_citation():
    gen = ExtractiveGenerator().generate("What was the margin in Q2 FY26?", HITS)
    result = finalize(gen.text, HITS)
    assert not result.refused
    assert "20 percent" in result.text and result.citations[0].page == 2


def test_extractive_generator_refuses_when_period_is_missing_or_terms_do_not_match():
    assert ExtractiveGenerator().generate("What was revenue in FY2019?", HITS).text == REFUSAL_TOKEN
    assert ExtractiveGenerator().generate("How many patents does Acme hold?", HITS).text == REFUSAL_TOKEN
