"""Evaluation questions and metrics.

Question file: one JSON object per line.
    {
      "id": "q001",
      "question": "What was Infosys's revenue in Q2 FY26?",
      "answerable": true,
      "evidence": [{"source": "INFY_Q2FY26_results.pdf", "page": 1}],
      "must_contain": ["44,490"],
      "company": "INFY",              # optional
      "tags": ["numeric", "quarterly"]  # optional, for slicing results
    }
Unanswerable questions have "answerable": false and no evidence; the right behaviour is to refuse.

A chunk is relevant when its (source file, page) is one of the question's evidence pages.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Any

from ..models import Answer, Hit


@dataclass
class EvalQuestion:
    id: str
    question: str
    answerable: bool
    evidence: list[tuple[str, int]] = field(default_factory=list)
    must_contain: list[str] = field(default_factory=list)
    company: str | None = None
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalQuestion":
        evidence = [(e["source"], int(e["page"])) for e in data.get("evidence", [])]
        answerable = bool(data.get("answerable", True))
        if answerable and not evidence:
            raise ValueError(f"question {data.get('id')} is answerable but lists no evidence pages")
        return cls(
            id=str(data["id"]),
            question=data["question"],
            answerable=answerable,
            evidence=evidence,
            must_contain=list(data.get("must_contain", [])),
            company=data.get("company"),
            tags=list(data.get("tags", [])),
        )


def load_questions(path: str | Path) -> list[EvalQuestion]:
    questions = []
    with Path(path).open() as fh:
        for line_number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                questions.append(EvalQuestion.from_dict(json.loads(line)))
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return questions


def normalize_for_match(text: str) -> str:
    text = text.lower().replace("₹", " ").replace("rs.", "rs ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def is_relevant(hit: Hit, evidence: set[tuple[str, int]]) -> bool:
    return (hit.chunk.source_name, hit.chunk.page) in evidence


def score_retrieval(hits: list[Hit], question: EvalQuestion, k: int) -> dict[str, float]:
    """recall@k: share of evidence pages found in the top k. hit@k: at least one found.
    rr: 1/rank of the first relevant chunk (0 if none), averaged into MRR."""
    evidence = set(question.evidence)
    top = hits[:k]
    found_pages = {(h.chunk.source_name, h.chunk.page) for h in top} & evidence
    first = next((rank for rank, h in enumerate(top, start=1) if is_relevant(h, evidence)), None)
    return {
        "recall": len(found_pages) / len(evidence) if evidence else 0.0,
        "hit": 1.0 if found_pages else 0.0,
        "rr": 1.0 / first if first else 0.0,
    }


def score_answer(answer: Answer, question: EvalQuestion) -> dict[str, Any]:
    evidence = set(question.evidence)
    cited = [(c.source_name, c.page) for c in answer.citations]
    correct_cites = sum(1 for c in cited if c in evidence)
    text = normalize_for_match(answer.answer)
    contains = all(normalize_for_match(s) in text for s in question.must_contain) if question.must_contain else None
    row: dict[str, Any] = {
        "refused": answer.refused,
        "n_citations": len(cited),
        "citation_precision": (correct_cites / len(cited)) if cited else None,
        "cites_evidence": correct_cites > 0,
        "contains_expected": contains,
    }
    if question.answerable:
        row["correct"] = (not answer.refused) and correct_cites > 0 and (contains is not False)
        row["false_refusal"] = answer.refused
        row["unsupported"] = (not answer.refused) and correct_cites == 0
    else:
        row["correct"] = answer.refused
        row["correct_refusal"] = answer.refused
        row["unsupported"] = not answer.refused  # answered something the corpus cannot support
    return row


def _avg(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    generated = [r for r in rows if "refused" in r]
    gen_answerable = [r for r in generated if r["answerable"]]
    gen_unanswerable = [r for r in generated if not r["answerable"]]
    precisions = [r["citation_precision"] for r in generated if r.get("citation_precision") is not None]
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    summary: dict[str, Any] = {
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_at_k": _avg([r["recall"] for r in answerable]),
        "hit_at_k": _avg([r["hit"] for r in answerable]),
        "mrr": _avg([r["rr"] for r in answerable]),
    }
    if generated:
        summary.update(
            {
                "answer_accuracy": _avg([1.0 if r["correct"] else 0.0 for r in gen_answerable]),
                "citation_precision": _avg(precisions),
                "false_refusal_rate": _avg([1.0 if r["false_refusal"] else 0.0 for r in gen_answerable]),
                "correct_refusal_rate": _avg([1.0 if r["correct_refusal"] else 0.0 for r in gen_unanswerable]),
                "unsupported_answer_rate": _avg([1.0 if r["unsupported"] else 0.0 for r in generated]),
                "input_tokens": sum(r.get("input_tokens", 0) for r in generated),
                "output_tokens": sum(r.get("output_tokens", 0) for r in generated),
            }
        )
    if latencies:
        summary["latency_p50_ms"] = int(median(latencies))
        summary["latency_p95_ms"] = int(sorted(latencies)[max(0, int(len(latencies) * 0.95 + 0.5) - 1)])
    return summary
