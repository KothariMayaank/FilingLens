"""Run the question set against one or more pipeline configurations and write a report.

Each configuration varies chunk size, retrieval mode, context headers and re-ranking.
Indexes are built in memory per distinct chunking setting and reused across retrieval
modes, so a full grid over a few hundred pages takes seconds with the hashing embedder
and a few minutes with a real one.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..answer import Finalized, Generator, finalize
from ..embeddings import Embedder
from ..ingest import ChunkingConfig, ingest_folder
from ..models import Answer, Usage
from ..retrieval import Reranker, RetrievalConfig, Retriever, detect_company
from ..store import MemoryStore
from .metrics import EvalQuestion, aggregate, score_answer, score_retrieval


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    chunk_size: int = 250
    chunk_overlap: int = 40
    contextual_headers: bool = True
    mode: str = "hybrid"
    rerank: bool = False
    k: int = 6

    @property
    def chunking(self) -> ChunkingConfig:
        return ChunkingConfig(self.chunk_size, self.chunk_overlap, self.contextual_headers)


def _grid(sizes: list[int], modes: list[str], headers: list[bool], rerank: list[bool]) -> list[PipelineConfig]:
    configs = []
    for size in sizes:
        for header in headers:
            for mode in modes:
                for rr in rerank:
                    name = f"{mode}-c{size}{'-hdr' if header else ''}{'-rerank' if rr else ''}"
                    configs.append(PipelineConfig(name, size, max(20, size // 6), header, mode, rr))
    return configs


GRIDS: dict[str, Callable[[], list[PipelineConfig]]] = {
    "single": lambda: [PipelineConfig("hybrid-c250-hdr")],
    "quick": lambda: _grid([250], ["bm25", "vector", "hybrid"], [True], [False]),
    "modes": lambda: [PipelineConfig(f"{m}-k{k}", mode=m, k=k) for m in ("bm25", "vector", "hybrid") for k in (3, 6, 10)],
    "default": lambda: _grid([120, 250, 400], ["bm25", "vector", "hybrid"], [False, True], [False]),
    "rerank": lambda: _grid([250], ["hybrid"], [True], [False, True]),
}


def evaluate_config(
    questions: list[EvalQuestion],
    store: MemoryStore,
    embedder: Embedder,
    config: PipelineConfig,
    generator: Generator | None = None,
    reranker: Reranker | None = None,
    use_question_company: bool = False,
    auto_company_filter: bool = True,
    strict: bool = True,
    aliases: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    retriever = Retriever(store, embedder, reranker)
    retrieval = RetrievalConfig(mode=config.mode, k=config.k, candidates=max(30, config.k * 3), rerank=config.rerank)
    companies = [{**c, "aliases": (aliases or {}).get(c["symbol"], [])} for c in store.list_companies()]
    rows = []
    for q in questions:
        started = time.perf_counter()
        company = q.company if use_question_company else (detect_company(q.question, companies) if auto_company_filter else None)
        hits = retriever.retrieve(q.question, retrieval, company)
        row: dict[str, Any] = {"id": q.id, "question": q.question, "answerable": q.answerable, "company_filter": company,
                               "tags": ",".join(q.tags)}
        if q.answerable:
            row.update(score_retrieval(hits, q, config.k))
        row["top_hits"] = " | ".join(f"{h.chunk.source_name}#p{h.chunk.page}" for h in hits[:3])
        if generator is not None:
            if hits:
                gen = generator.generate(q.question, hits)
                final = finalize(gen.text, hits, strict=strict)
                usage = Usage(gen.input_tokens, gen.output_tokens)
            else:
                final, usage = Finalized("", [], True, "no_relevant_documents"), Usage()
            answer = Answer(q.question, final.text, final.citations, final.refused, final.refusal_reason, company,
                            generator.name, 0, usage, hits)
            row.update(score_answer(answer, q))
            row["answer"] = answer.answer
            row["input_tokens"] = usage.input_tokens
            row["output_tokens"] = usage.output_tokens
        row["latency_ms"] = int((time.perf_counter() - started) * 1000)
        rows.append(row)
    summary = {"config": config.name, **asdict(config), **aggregate(rows)}
    return summary, rows


def build_index(corpus: str | Path, embedder: Embedder, chunking: ChunkingConfig) -> MemoryStore:
    store = MemoryStore()
    results = ingest_folder(store, embedder, corpus, chunking)
    failed = [r for r in results if r.status == "failed"]
    if failed:
        raise RuntimeError(f"{len(failed)} corpus files failed to ingest, e.g. {failed[0].source}: {failed[0].reason}")
    return store


def run_grid(
    questions: list[EvalQuestion],
    corpus: str | Path | None,
    embedder: Embedder,
    configs: list[PipelineConfig],
    generator: Generator | None = None,
    reranker: Reranker | None = None,
    use_question_company: bool = False,
    progress: Callable[[str], None] = print,
    prebuilt: MemoryStore | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Evaluate each config. With `prebuilt`, every config runs on that one index (chunking settings
    are ignored); otherwise the corpus is indexed once per distinct chunking setting."""
    indexes: dict[ChunkingConfig, MemoryStore] = {}
    summaries = []
    all_rows: dict[str, list[dict[str, Any]]] = {}
    for config in configs:
        if config.rerank and reranker is None:
            progress(f"skipping {config.name}: no reranker available")
            continue
        if prebuilt is not None:
            store = prebuilt
        else:
            if config.chunking not in indexes:
                progress(f"indexing corpus: chunk_size={config.chunk_size} headers={config.contextual_headers}")
                indexes[config.chunking] = build_index(corpus, embedder, config.chunking)
            store = indexes[config.chunking]
        summary, rows = evaluate_config(questions, store, embedder, config, generator, reranker,
                                        use_question_company, aliases=aliases)
        summary["embedder"] = embedder.name
        summary["generator"] = generator.name if generator else None
        summaries.append(summary)
        all_rows[config.name] = rows
        progress(f"{config.name}: recall@{config.k}={summary['recall_at_k']} mrr={summary['mrr']}"
                 + (f" accuracy={summary.get('answer_accuracy')}" if generator else ""))
    return summaries, all_rows


def rank_key(summary: dict[str, Any]) -> tuple:
    """Order configurations: answer accuracy first, then fewest unsupported answers, then retrieval quality."""
    return (summary.get("answer_accuracy") or 0, -(summary.get("unsupported_answer_rate") or 0),
            summary.get("recall_at_k") or 0, summary.get("mrr") or 0)


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_markdown(summaries: list[dict[str, Any]], corpus_note: str = "") -> str:
    has_gen = any("answer_accuracy" in s for s in summaries)
    cols = [("config", "Config"), ("k", "k"), ("recall_at_k", "Recall@k"), ("hit_at_k", "Hit@k"), ("mrr", "MRR")]
    if has_gen:
        cols += [("answer_accuracy", "Answer acc."), ("citation_precision", "Citation prec."),
                 ("correct_refusal_rate", "Correct refusals"), ("false_refusal_rate", "False refusals"),
                 ("unsupported_answer_rate", "Unsupported")]
    cols.append(("latency_p50_ms", "p50 ms"))
    ranked = sorted(summaries, key=rank_key, reverse=True)
    first = summaries[0] if summaries else {}
    lines = [
        "# Evaluation report",
        "",
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        f"{first.get('questions', 0)} questions ({first.get('answerable', 0)} answerable, {first.get('unanswerable', 0)} unanswerable). "
        f"Embedder: `{first.get('embedder')}`. Generator: `{first.get('generator')}`.",
    ]
    if corpus_note:
        lines += ["", corpus_note]
    lines += ["", "| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for s in ranked:
        lines.append("| " + " | ".join(_fmt(s.get(key)) for key, _ in cols) + " |")
    lines += [
        "",
        "Recall@k: share of evidence pages retrieved in the top k chunks. Hit@k: at least one evidence page retrieved. "
        "MRR: mean of 1/rank of the first relevant chunk. Answer acc.: answerable questions answered with a citation "
        "to an evidence page and every expected figure present. Citation prec.: share of citations that point at an "
        "evidence page. Correct refusals: unanswerable questions refused. False refusals: answerable questions refused. "
        "Unsupported: answers that cite no evidence page, or answer an unanswerable question.",
    ]
    return "\n".join(lines) + "\n"


def write_report(out_dir: str | Path, summaries: list[dict[str, Any]], rows: dict[str, list[dict[str, Any]]], corpus_note: str = "") -> Path:
    out = Path(out_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))
    (out / "summary.md").write_text(render_markdown(summaries, corpus_note))
    for name, config_rows in rows.items():
        keys: list[str] = []
        for row in config_rows:
            keys += [k for k in row if k not in keys]
        with (out / f"{name}.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(config_rows)
    # Error analysis: the questions the best configuration still gets wrong.
    best = render_failures(summaries, rows)
    (out / "failures.md").write_text(best)
    return out


def render_failures(summaries: list[dict[str, Any]], rows: dict[str, list[dict[str, Any]]]) -> str:
    if not summaries:
        return ""
    best = max(summaries, key=rank_key)
    lines = [f"# Failures for best config `{best['config']}`", ""]
    for row in rows[best["config"]]:
        failed_retrieval = row["answerable"] and row.get("hit", 1.0) == 0.0
        failed_answer = "correct" in row and not row["correct"]
        if not (failed_retrieval or failed_answer):
            continue
        kind = "retrieval miss" if failed_retrieval else ("wrong refusal" if row.get("refused") else "wrong answer")
        lines.append(f"- **{row['id']}** ({kind}) {row['question']}")
        lines.append(f"  - top hits: {row.get('top_hits') or 'none'}")
        if "answer" in row:
            lines.append(f"  - answer: {row['answer'] or '(refused: ' + str(row.get('refused')) + ')'}")
    if len(lines) == 2:
        lines.append("No failures.")
    return "\n".join(lines) + "\n"
