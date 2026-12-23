# FilingLens

Ask questions of Indian company filings and get answers that cite the exact page they came from.

> "What final dividend did the board recommend for FY25?"
> The board recommended a final dividend of Rs 4.5 per equity share for FY25, subject to shareholder approval **[1]**.
> **[1]** Kaveri Textiles Ltd, Annual Report FY2024-25, page 6

FilingLens indexes annual reports, quarterly results and exchange announcements. It retrieves the relevant passages with hybrid search and has an LLM answer **only** from those passages. Every claim must cite a numbered source, and the citations are checked: answers that cite nothing are withheld. When the filings don't contain the answer, it says so instead of guessing.

It ships with an **evaluation harness**. A labelled question set measures retrieval recall, citation precision, answer accuracy and refusal behaviour across pipeline configurations, and CI fails if quality regresses.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest (daily GitHub Action / CLI)"]
        BSE[BSE announcements] --> DL[Download PDF]
        Folder[PDF folder] --> X
        DL --> X[Extract text per page<br/>strip running headers]
        X --> C[Chunk within pages<br/>+ context header]
        C --> E[Embed<br/>bge-small, local CPU]
    end
    E --> PG[(Postgres<br/>pgvector HNSW<br/>+ tsvector GIN)]
    Q[Question] --> D[Detect company]
    D --> K[Keyword search] & V[Vector search]
    PG --> K & V
    K & V --> F[Reciprocal rank fusion<br/>optional cross-encoder rerank]
    F --> L[LLM with numbered sources]
    L --> CV[Validate and renumber citations<br/>refuse if unsupported]
    CV --> UI[Next.js UI<br/>answer + source pages]
```

| Layer | Choice | Why |
|---|---|---|
| Parsing | pypdf, per page, repeated header/footer removal | Chunks never cross a page, so every citation points at one exact page |
| Chunking | ~250 words, sentence-aligned, 40-word overlap, context header | A chunk saying "Revenue rose 11%" is useless unless the index knows which company and filing it is from |
| Keyword search | BM25 (in memory) / Postgres full text with OR-ed terms | Exact figures, tickers, "Q2 FY26": things embeddings blur |
| Vector search | BAAI/bge-small-en-v1.5 via fastembed (ONNX, CPU) | Paraphrases ("earned after tax" vs "profit after tax") with no per-query API cost |
| Fusion | Reciprocal rank fusion (k=60) | Combines rankers without calibrating BM25 scores against cosine similarity |
| Generation | Anthropic or any OpenAI-compatible API (Groq, Ollama), or an offline extractive baseline | The provider is configuration, not a dependency |
| Guardrails | Citation validation, renumbering, strict refusal, period-word checks | An answer you cannot check against the filing is not shown |
| Storage | Postgres + pgvector (Supabase/Neon/Docker), or in-memory with file persistence | One database for both halves of hybrid search |
| API | FastAPI, per-IP token-bucket rate limit, query log with latency, tokens and cost | Production concerns, not just a notebook |

## Quick start (offline, about two minutes)

No API keys, no database, no model download. This uses the hashing embedder and the extractive answerer on the synthetic demo corpus.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m filinglens.cli ingest-folder data/demo
python -m filinglens.cli ask "Who are the statutory auditors of Kaveri Textiles?"
uvicorn filinglens.api:app --reload          # API on :8000

cd ../frontend && npm install && npm run dev  # UI on :3000
```

Then switch on the real components in `.env` (see `.env.example`): `EMBEDDER=fastembed`, `LLM_PROVIDER=anthropic` with a key, or `LLM_PROVIDER=openai` pointed at Groq or a local Ollama for a free setup. Delete `backend/index/` and re-ingest after changing the embedder; the store refuses to mix embeddings from different models.

## Full stack with Docker

```bash
cp .env.example .env    # add your LLM key
docker compose up --build
docker compose run --rm api python -m filinglens.cli ingest-folder data/demo
open http://localhost:3000
```

## Adding real filings

**From a folder (most reliable).** Download annual reports and results PDFs from company investor-relations pages, BSE or NSE, and lay them out as:

```
data/filings/INFY/company.json                    {"name": "Infosys Ltd"}
data/filings/INFY/Q2FY26_results.pdf
data/filings/INFY/Q2FY26_results.json             {"title": "Q2 FY26 results", "doc_type": "results",
                                                   "filed_on": "2025-10-16", "source_url": "https://..."}
```

Then run `python -m filinglens.cli ingest-folder data/filings`. Sidecar JSON is optional; without it, titles come from file names. Re-running is safe: files already indexed are skipped by SHA-256 checksum.

**From BSE automatically.** `python -m filinglens.cli ingest-bse --symbols INFY,TCS --days 120` lists recent announcements for the companies in `config/companies.json`. It keeps results, presentations, transcripts and annual reports, downloads the PDFs and indexes them. `.github/workflows/ingest.yml` runs this Monday to Saturday against your production database once the `DATABASE_URL` secret is set. BSE has no official API: this uses the JSON endpoint behind its website. It is polite (delays, small batches), defensive (bad rows are reported, not fatal), and may need updating if BSE changes the endpoint. Check BSE's terms before running it at scale.

Scanned PDFs with no text layer are reported as failed with a note that they need OCR.

## Evaluation

```bash
python -m filinglens.cli eval --questions eval/demo_questions.jsonl --corpus data/demo --grid default
```

This writes `eval/results/<timestamp>/` containing a summary table (`summary.md`, `summary.json`), a per-question CSV for each configuration, and `failures.md`, which lists every miss for the best configuration with its top hits and answer. That last file is where error analysis starts.

| Metric | Definition |
|---|---|
| Recall@k | Share of a question's evidence pages that appear in the top k retrieved chunks |
| Hit@k | At least one evidence page retrieved |
| MRR | Mean of 1 / rank of the first relevant chunk |
| Answer accuracy | Answerable question answered, citing an evidence page, with every expected figure present |
| Citation precision | Share of citations that point at an evidence page |
| Correct refusals | Unanswerable questions that were refused |
| False refusals | Answerable questions that were refused |
| Unsupported | Answers citing no evidence page, plus answers to unanswerable questions |

Grids: `quick` (three retrieval modes), `default` (chunk size 120/250/400 × modes × context headers on/off), `rerank` (with and without the cross-encoder). Use `--limit` to cap LLM spend and `--retrieval-only` to skip generation entirely.

### Demo corpus results (synthetic, offline baseline)

`data/demo` holds three **fictional** companies with nine generated PDFs (30 pages) and 55 questions, 10 of them deliberately unanswerable. Every figure is invented, which is what makes the ground truth exact. The configuration here is the hashing embedder plus the extractive answerer, with no LLM and no network:

| Config | Recall@6 | MRR | Answer acc. | Correct refusals |
|---|---|---|---|---|
| bm25, with context headers | 1.00 | 1.00 | 0.93 | 0.90 |
| hybrid, with context headers | 1.00 | 0.90 | 0.93 | 0.90 |
| hybrid, no headers | 1.00 | 0.74 | 0.93 | 1.00 |

Context headers lift MRR from 0.74 to 0.90–1.00, because the right quarter's release ranks first instead of the other quarter's. The three remaining misses are all paraphrases ("how much did X earn after tax"). The extractive baseline cannot bridge those; an LLM can. These pages are too short for chunk size to matter. **Treat these numbers as a smoke test, not a result.**

### Building a real evaluation set

1. Index 30–50 companies' recent annual reports and results.
2. Write 100–150 questions by hand while reading the filings. Record the file and page where each answer lives and the figure that must appear. Mix numeric lookups, quarter comparisons, qualitative questions (risks, guidance) and paraphrases.
3. Add about 20% unanswerable questions: periods not indexed, facts filings never state (share price targets), companies not indexed.
4. Run `--grid default` with `EMBEDDER=fastembed`, then the best setting with your LLM. Read `failures.md`, fix one cause, and re-run.

The format is one JSON object per line; see `filinglens/evaluation/metrics.py`.

## Tests and CI

`pytest` covers parsing, chunking, BM25, fusion, company detection, citation parsing and renumbering, refusals, LLM clients, the BSE client, idempotent ingest, store persistence, rate limiting, metrics, the HTTP API and the Postgres store. HTTP is faked with recorded payloads. The Postgres tests run when `TEST_DATABASE_URL` points at a database with pgvector.

GitHub Actions runs every test against a real pgvector service container. It then runs the evaluation on the demo corpus as a **regression gate**: the build fails if recall@6 drops below 0.9 or answer accuracy below 0.8. Finally it type-checks and builds the frontend.

## Deploying

- **Database:** Supabase or Neon, both with pgvector, on their free tiers. Set `DATABASE_URL`.
- **API:** Render, Railway or Fly.io from `backend/Dockerfile`. Set `STORE=postgres`, `EMBEDDER=fastembed`, the LLM settings and `CORS_ORIGINS`.
- **Frontend:** Vercel with `API_URL` set to the API's public URL. The Next.js rewrite proxies `/api/*`, so the browser never needs CORS.
- **Ingest:** add `DATABASE_URL` as a repository secret; the daily workflow does the rest.

## Limitations

- Tables are extracted as text. Multi-column financial statements lose their structure, so "revenue in the consolidated statement, column 2" questions are weak. Table-aware parsing is the obvious next step.
- No OCR: scanned filings are skipped.
- Company detection matches names and tickers, not aliases ("RIL").
- Rate limiting and the per-process index are in memory, so they are per-instance. Use Postgres and a shared limiter (Redis) to run several instances.

## Project layout

```
backend/
  filinglens/       text.py (parse, chunk), embeddings.py, bm25.py, store/ (memory, postgres),
                    retrieval.py, llm.py, answer.py, service.py, api.py, cli.py,
                    ingest/ (pipeline, folder, bse), evaluation/ (metrics, runner)
  tests/            pytest suite, fixtures/
  data/demo/        synthetic corpus (regenerate: python scripts/make_demo_corpus.py)
  eval/             demo_questions.jsonl
  config/           companies.json (symbols and BSE codes)
frontend/           Next.js app: question box, answer with citation markers, source slips
.github/workflows/  ci.yml, ingest.yml
```

## Disclaimer

Answers can be wrong. Always check the cited page. Not investment advice.
