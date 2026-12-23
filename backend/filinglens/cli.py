"""Command line: ingest filings, ask questions, run evaluations.

    python -m filinglens.cli ingest-folder data/demo
    python -m filinglens.cli ingest-bse --symbols INFY,TCS --days 120
    python -m filinglens.cli ask "What was Infosys's revenue in Q2 FY26?"
    python -m filinglens.cli eval --questions eval/demo_questions.jsonl --corpus data/demo --grid quick
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from .config import Settings
from .ingest import ChunkingConfig, ingest_folder

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _chunking(settings: Settings) -> ChunkingConfig:
    return ChunkingConfig(settings.chunk_size, settings.chunk_overlap, settings.contextual_headers)


def _service(settings: Settings):
    from .service import FilingsService

    return FilingsService.from_settings(settings)


def _report(results) -> int:
    counts = Counter(r.status for r in results)
    for r in results:
        if r.status == "failed":
            print(f"  FAILED {r.source}: {r.reason}")
    print(f"added {counts['added']}, skipped {counts['skipped']} (already indexed), failed {counts['failed']}; "
          f"{sum(r.chunks for r in results)} new chunks")
    return 1 if counts["failed"] and not counts["added"] and not counts["skipped"] else 0


def cmd_ingest_folder(args: argparse.Namespace, settings: Settings) -> int:
    service = _service(settings)
    results = ingest_folder(service.store, service.embedder, args.path, _chunking(settings), force=args.force)
    if hasattr(service.store, "save"):
        service.store.save()
    return _report(results)


class keep_awake:
    """Ask Windows not to sleep while a long ingest runs (the same call video players make). The
    request ends with the process, and nothing else on the system changes. No-op elsewhere."""

    def __enter__(self):
        self._on = False
        if sys.platform == "win32":
            import ctypes

            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            self._on = bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
        return self

    def __exit__(self, *exc):
        if self._on:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        return False


def load_companies(path: Path) -> list[dict[str, str]]:
    return json.loads(path.read_text())


def cmd_ingest_bse(args: argparse.Namespace, settings: Settings) -> int:
    from .ingest.bse import ingest_bse

    companies = load_companies(Path(args.companies))
    if args.symbols:
        wanted = {s.strip().upper() for s in args.symbols.split(",")}
        companies = [c for c in companies if c["symbol"] in wanted]
        missing = wanted - {c["symbol"] for c in companies}
        if missing:
            print(f"not in {args.companies}: {', '.join(sorted(missing))}", file=sys.stderr)
    service = _service(settings)

    def save(_symbol: str) -> None:
        if hasattr(service.store, "save"):
            service.store.save()

    with keep_awake():
        results = ingest_bse(service.store, service.embedder, companies, args.days, args.max_per_company,
                             _chunking(settings), progress=lambda line: print(line, flush=True), on_company_done=save,
                             save_dir=args.save_dir or None)
    save("")
    return _report(results)


def cmd_export_manifest(args: argparse.Namespace, settings: Settings) -> int:
    """Write the list of indexed filings (with source URLs) so others can rebuild the same corpus."""
    service = _service(settings)
    docs = [d.to_dict() for d in service.store.list_documents() if d.source_url]
    keep = ("company", "company_name", "title", "doc_type", "filed_on", "source_url", "source_name", "checksum", "page_count")
    rows = [{k: d[k] for k in keep} for d in docs]
    Path(args.out).write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {len(rows)} filings to {args.out}")
    return 0


def cmd_fetch_manifest(args: argparse.Namespace, settings: Settings) -> int:
    """Download the filings in a manifest into <out>/<SYMBOL>/, ready for ingest-folder."""
    import hashlib

    from .ingest.bse import BSEClient, HEADERS

    client = BSEClient()
    rows = json.loads(Path(args.manifest).read_text())
    ok = 0
    for row in rows:
        folder = Path(args.out) / row["company"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "company.json").write_text(json.dumps({"name": row["company_name"]}, indent=2) + "\n")
        pdf = folder / row["source_name"]
        sidecar = {k: row[k] for k in ("title", "doc_type", "filed_on", "source_url")}
        pdf.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
        if not pdf.exists():
            response = client.session.get(row["source_url"], timeout=client.download_timeout,
                                          headers={**HEADERS, "Accept": "application/pdf,*/*"})
            if response.status_code != 200 or response.content[:5] != b"%PDF-":
                print(f"FAILED {row['company']} {row['title'][:60]}: HTTP {response.status_code}")
                continue
            pdf.write_bytes(response.content)
        if row.get("checksum") and hashlib.sha256(pdf.read_bytes()).hexdigest() != row["checksum"]:
            print(f"WARNING {pdf.name}: checksum differs from the manifest (the exchange may have replaced the file)")
        ok += 1
        print(f"ok {row['company']}: {row['title'][:70]}", flush=True)
    print(f"{ok} of {len(rows)} filings in {args.out}")
    return 0 if ok == len(rows) else 1


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    answer = _service(settings).ask(args.question, args.company)
    if args.json:
        print(json.dumps(answer.to_dict(include_retrieved=True), indent=2))
        return 0
    if answer.refused:
        print(f"Not enough evidence in the indexed filings to answer ({answer.refusal_reason}).")
    else:
        print(answer.answer)
        print()
        for c in answer.citations:
            print(f"[{c.number}] {c.company_name}: {c.title}, page {c.page}" + (f"  {c.source_url}" if c.source_url else ""))
    cost = f", ${answer.usage.cost_usd:.5f}" if answer.usage.cost_usd is not None else ""
    print(f"\n({answer.model}, {answer.latency_ms} ms, {answer.usage.input_tokens}+{answer.usage.output_tokens} tokens{cost})")
    return 0


def cmd_stats(args: argparse.Namespace, settings: Settings) -> int:
    service = _service(settings)
    print(json.dumps(service.store.stats(), indent=2))
    for company in service.store.list_companies():
        print(f"  {company['symbol']:<10} {company['name']:<40} {company['documents']:>4} docs {company['chunks']:>6} chunks")
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    from .answer import make_generator
    from .embeddings import make_embedder
    from .evaluation import GRIDS, load_questions, run_grid, write_report
    from .llm import make_llm
    from .retrieval import CrossEncoderReranker

    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    embedder = make_embedder(settings.embedder, settings.embedding_model)
    generator = None
    if not args.retrieval_only:
        llm = None
        if settings.llm_provider != "extractive":
            llm = make_llm(settings.llm_provider, api_key=settings.llm_api_key, model=settings.llm_model,
                           base_url=settings.llm_base_url, timeout=settings.llm_timeout_s)
        generator = make_generator(settings.llm_provider, llm, settings.llm_max_tokens)
    configs = GRIDS[args.grid]()
    reranker = None
    if any(c.rerank for c in configs):
        try:
            reranker = CrossEncoderReranker(settings.reranker_model)
        except RuntimeError as exc:
            print(f"reranker unavailable: {exc}", file=sys.stderr)
    from .service import load_aliases

    aliases = load_aliases(settings.companies_file)
    if args.index:
        from .store import MemoryStore

        store = MemoryStore(args.index)
        store.check_embedder(embedder.name)
        summaries, rows = run_grid(questions, None, embedder, configs, generator, reranker, args.use_question_company,
                                   prebuilt=store, aliases=aliases)
    else:
        summaries, rows = run_grid(questions, args.corpus, embedder, configs, generator, reranker,
                                   args.use_question_company, aliases=aliases)
    out = write_report(args.out, summaries, rows, args.note)
    print(f"\nreport written to {out}/summary.md")
    print((out / "summary.md").read_text())

    if args.fail_under_recall is not None:
        best = max(s["recall_at_k"] or 0 for s in summaries)
        if best < args.fail_under_recall:
            print(f"best recall@k {best:.2f} is below the required {args.fail_under_recall:.2f}", file=sys.stderr)
            return 1
    if args.fail_under_accuracy is not None and generator is not None:
        best = max(s.get("answer_accuracy") or 0 for s in summaries)
        if best < args.fail_under_accuracy:
            print(f"best answer accuracy {best:.2f} is below the required {args.fail_under_accuracy:.2f}", file=sys.stderr)
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="filinglens", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest-folder", help="index PDFs laid out as <path>/<SYMBOL>/*.pdf")
    p.add_argument("path")
    p.add_argument("--force", action="store_true", help="re-index files even if already indexed")
    p.set_defaults(func=cmd_ingest_folder)

    p = sub.add_parser("ingest-bse", help="download and index recent BSE announcements")
    p.add_argument("--companies", default=str(CONFIG_DIR / "companies.json"))
    p.add_argument("--symbols", help="comma-separated subset of symbols, e.g. INFY,TCS")
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--max-per-company", type=int, default=15)
    p.add_argument("--save-dir", default="data/filings", help="keep downloaded PDFs here ('' to discard them)")
    p.set_defaults(func=cmd_ingest_bse)

    p = sub.add_parser("export-manifest", help="list indexed filings with source URLs, for reproducing the corpus")
    p.add_argument("--out", default="eval/real_corpus_manifest.json")
    p.set_defaults(func=cmd_export_manifest)

    p = sub.add_parser("fetch-manifest", help="download the filings listed in a manifest, for ingest-folder")
    p.add_argument("--manifest", default="eval/real_corpus_manifest.json")
    p.add_argument("--out", default="data/filings")
    p.set_defaults(func=cmd_fetch_manifest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--company", help="restrict to one symbol")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("stats", help="show what is indexed")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("eval", help="run the evaluation question set over a grid of configurations")
    p.add_argument("--questions", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", help="folder of PDFs laid out like ingest-folder expects (re-chunked per config)")
    source.add_argument("--index", help="an existing index directory; only retrieval settings vary (use --grid modes)")
    p.add_argument("--grid", default="quick", choices=["single", "quick", "modes", "default", "rerank"])
    p.add_argument("--out", default="eval/results")
    p.add_argument("--limit", type=int, help="only the first N questions (to cap LLM cost)")
    p.add_argument("--retrieval-only", action="store_true", help="skip answer generation")
    p.add_argument("--use-question-company", action="store_true", help="filter by each question's company field")
    p.add_argument("--note", default="", help="text added under the report title, e.g. what the corpus is")
    p.add_argument("--fail-under-recall", type=float)
    p.add_argument("--fail-under-accuracy", type=float)
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return args.func(args, Settings.from_env())


if __name__ == "__main__":
    raise SystemExit(main())
