"""Turn retrieved chunks into a cited answer, and police the citations.

The model sees numbered sources and must cite every claim as [n]. Afterwards:
- citations to numbers that were never shown are stripped,
- remaining citations are renumbered 1..m in order of first use, and only cited sources are returned,
- an answer with no valid citation is refused (strict mode), because an uncited answer
  cannot be checked against the filing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM
from .models import Citation, Hit
from .text import split_sentences, tokenize

REFUSAL_TOKEN = "INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = f"""You answer questions about Indian listed companies using ONLY the numbered sources provided, \
which are excerpts from stock-exchange filings, results releases and annual reports.

Rules:
1. Every sentence that states a fact must end with the number of the source it comes from, like [2] or [1][3].
2. Copy figures exactly as written in the source, with their units and period (for example "Rs 1,482.6 crore in Q2 FY26").
3. If two sources disagree, say so and cite both.
4. Do not use outside knowledge, and do not calculate figures the sources do not state unless the question asks you to; \
if you do calculate, show the inputs with their citations.
5. If the sources do not contain the answer, reply with exactly {REFUSAL_TOKEN} and nothing else.
6. Be concise: two to five sentences, plain prose, no headings."""


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        c = hit.chunk
        filed = f", filed {c.filed_on}" if c.filed_on else ""
        blocks.append(f"[{number}] {c.company_name} ({c.company}) | {c.title}{filed} | page {c.page}\n{c.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, hits: list[Hit]) -> str:
    return f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"


_CITATION_GROUP = re.compile(r"\[(\s*\d+\s*(?:[,;]\s*\d+\s*)*)\]")


def extract_citations(text: str) -> list[int]:
    """All cited numbers in order of first appearance: handles [1], [1, 3], [1;2] and [1][2]."""
    seen: list[int] = []
    for group in _CITATION_GROUP.finditer(text):
        for number in re.findall(r"\d+", group.group(1)):
            n = int(number)
            if n not in seen:
                seen.append(n)
    return seen


@dataclass
class Finalized:
    text: str
    citations: list[Citation]
    refused: bool
    refusal_reason: str | None
    invalid_citations: list[int] = field(default_factory=list)


def finalize(raw: str, hits: list[Hit], strict: bool = True) -> Finalized:
    text = raw.strip()
    if not text or text.upper().startswith(REFUSAL_TOKEN) or text.strip(" .").upper() == REFUSAL_TOKEN:
        return Finalized("", [], True, "insufficient_evidence")

    cited = extract_citations(text)
    valid = [n for n in cited if 1 <= n <= len(hits)]
    invalid = [n for n in cited if n not in valid]
    renumber = {old: new for new, old in enumerate(valid, start=1)}

    def _rewrite(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        kept = sorted({renumber[n] for n in numbers if n in renumber})
        return "".join(f"[{n}]" for n in kept)

    text = _CITATION_GROUP.sub(_rewrite, text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    if not valid and strict:
        return Finalized("", [], True, "no_valid_citations", invalid)

    citations = [Citation.from_chunk(renumber[old], hits[old - 1].chunk) for old in valid]
    return Finalized(text, citations, False, None, invalid)


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class Generator:
    name: str

    def generate(self, question: str, hits: list[Hit]) -> Generation:  # pragma: no cover - interface
        raise NotImplementedError


class LLMGenerator(Generator):
    def __init__(self, llm: LLM, max_tokens: int = 600):
        self.llm = llm
        self.max_tokens = max_tokens
        self.name = llm.model

    def generate(self, question: str, hits: list[Hit]) -> Generation:
        completion = self.llm.complete(SYSTEM_PROMPT, build_prompt(question, hits), self.max_tokens)
        return Generation(completion.text, completion.input_tokens, completion.output_tokens, completion.model)


_PERIOD_TOKEN = re.compile(r"^(fy\d{2,4}|q[1-4]|h[12]|(19|20)\d{2})$")


class ExtractiveGenerator(Generator):
    """Offline baseline: answers with the best-matching sentence(s), verbatim, with citations.

    It never paraphrases, so it cannot misstate a number, but it also cannot combine facts.
    Period words in the question (FY26, Q2, 2025) must appear in a source for it to answer;
    otherwise it refuses. Useful for tests, CI and as the floor an LLM has to beat.
    """

    name = "extractive"

    def __init__(self, min_coverage: float = 0.5, max_sentences: int = 2):
        self.min_coverage = min_coverage
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[Hit]) -> Generation:
        q_terms = set(tokenize(question))
        if not q_terms:
            return Generation(REFUSAL_TOKEN, 0, 0, self.name)
        required = {t for t in q_terms if _PERIOD_TOKEN.match(t)}

        scored: list[tuple[float, int, str]] = []
        for number, hit in enumerate(hits, start=1):
            chunk = hit.chunk
            chunk_terms = set(tokenize(chunk.search_text))
            if required and not required <= chunk_terms:
                continue
            # The company's own name says nothing about whether this passage answers the question,
            # so it does not count towards coverage.
            content_terms = q_terms - set(tokenize(f"{chunk.company_name} {chunk.company}"))
            if not content_terms:
                continue
            header = chunk.search_text[: len(chunk.search_text) - len(chunk.text)] if chunk.search_text.endswith(chunk.text) else ""
            header_terms = set(tokenize(header))
            for sentence in split_sentences(chunk.text):
                sentence_terms = set(tokenize(sentence))
                if not content_terms & sentence_terms:
                    continue
                coverage = len(content_terms & (sentence_terms | header_terms)) / len(content_terms)
                bonus = 0.05 if re.search(r"\d", sentence) else 0.0
                rank_penalty = 0.01 * (number - 1)
                scored.append((coverage + bonus - rank_penalty, number, sentence))

        if not scored:
            return Generation(REFUSAL_TOKEN, 0, 0, self.name)
        scored.sort(key=lambda item: -item[0])
        best_score = scored[0][0]
        if best_score < self.min_coverage:
            return Generation(REFUSAL_TOKEN, 0, 0, self.name)

        picked: list[tuple[int, str]] = []
        for score, number, sentence in scored:
            if len(picked) == self.max_sentences:
                break
            if score < best_score - 0.15 or any(sentence == s for _, s in picked):
                continue
            picked.append((number, sentence))
        text = " ".join(f"{sentence.rstrip(' .;')} [{number}]." for number, sentence in picked)
        return Generation(text, 0, 0, self.name)


def make_generator(provider: str, llm: LLM | None = None, max_tokens: int = 600) -> Generator:
    if provider == "extractive":
        return ExtractiveGenerator()
    if llm is None:
        raise ValueError("an LLM client is required for provider " + provider)
    return LLMGenerator(llm, max_tokens)
