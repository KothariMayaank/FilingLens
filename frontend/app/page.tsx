"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { AnswerText } from "@/components/AnswerText";
import { api, AskResponse, Company, REFUSAL_COPY, sourceHref, Stats } from "@/lib/api";

const DEMO_EXAMPLES = [
  "What final dividend did Kaveri Textiles recommend for FY25?",
  "What was Deccan Software's EBITDA margin in Q2 FY26?",
  "What were Malnad Power's Scope 1 and 2 emissions in FY25?",
  "Has Kaveri Textiles announced a share buyback?",
];

const REAL_EXAMPLES: Record<string, string> = {
  RELIANCE: "What did Reliance report as consolidated revenue for the June quarter?",
  HDFCBANK: "What was HDFC Bank's net interest margin in the latest quarter?",
  TCS: "How many employees did TCS have at the end of the quarter?",
  INFY: "What revenue guidance did Infosys give for FY27?",
  ICICIBANK: "What was ICICI Bank's gross NPA ratio last quarter?",
  ITC: "How did ITC's cigarette business perform last quarter?",
  SBIN: "What was SBI's net profit in the latest quarter?",
  MARUTI: "How many vehicles did Maruti Suzuki sell last quarter?",
};

function pickExamples(companies: Company[]): string[] {
  const withExamples = companies.filter((c) => REAL_EXAMPLES[c.symbol]);
  if (withExamples.length < 2) return DEMO_EXAMPLES;
  const latest = `When was the latest ${withExamples[1].name} filing?`;
  return [...withExamples.slice(0, 3).map((c) => REAL_EXAMPLES[c.symbol]), latest];
}

const DOC_TYPE: Record<string, string> = {
  annual_report: "Annual report",
  results: "Results",
  investor_presentation: "Investor presentation",
  call_transcript: "Call transcript",
  announcement: "Announcement",
};

function formatDate(iso: string | null) {
  if (!iso) return null;
  return new Date(iso + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [company, setCompany] = useState("");
  const [companies, setCompanies] = useState<Company[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [active, setActive] = useState<number | null>(null);
  const slips = useRef<Record<number, HTMLElement | null>>({});

  useEffect(() => {
    api.companies().then(setCompanies).catch(() => setCompanies([]));
    api.stats().then(setStats).catch(() => setStats(null));
    // Shareable links: /?q=...&company=SYMBOL asks that question on load.
    const params = new URLSearchParams(window.location.search);
    const q = params.get("q");
    const c = params.get("company") ?? "";
    if (c) setCompany(c);
    if (q) void ask(q, c);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function ask(q: string, companyOverride?: string) {
    const trimmed = q.trim();
    if (trimmed.length < 3 || loading) return;
    const symbol = companyOverride ?? company;
    setQuestion(trimmed);
    setLoading(true);
    setError(null);
    setActive(null);
    const url = new URL(window.location.href);
    url.searchParams.set("q", trimmed);
    if (symbol) url.searchParams.set("company", symbol);
    else url.searchParams.delete("company");
    window.history.replaceState(null, "", url);
    try {
      setResult(await api.ask(trimmed, symbol || null));
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : "The question could not be sent. Check that the API is running.");
    } finally {
      setLoading(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  function showSource(n: number) {
    setActive(n);
    slips.current[n]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  const filteredName = result?.company_filter
    ? companies.find((c) => c.symbol === result.company_filter)?.name ?? result.company_filter
    : null;

  return (
    <div className="shell">
      <header className="masthead">
        <h1 className="wordmark">FilingLens</h1>
        <p className="tagline">Answers from Indian company filings, with the page they came from.</p>
        {stats && stats.documents > 0 && (
          <p className="corpus">
            {stats.documents} filings, {stats.pages} pages, {stats.companies} companies indexed
          </p>
        )}
      </header>

      <form className="ask" onSubmit={onSubmit}>
        <label htmlFor="question" className="sr-only">
          Your question
        </label>
        <textarea
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void ask(question);
            }
          }}
          placeholder="Ask about results, dividends, auditors, risks, guidance..."
          rows={2}
          maxLength={500}
        />
        <div className="ask-row">
          <label className="company-pick">
            <span>Company</span>
            <select value={company} onChange={(e) => setCompany(e.target.value)}>
              <option value="">Any (detected from the question)</option>
              {companies.map((c) => (
                <option key={c.symbol} value={c.symbol}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
          <button type="submit" className="ask-button" disabled={loading || question.trim().length < 3}>
            {loading ? "Reading filings" : "Ask"}
          </button>
        </div>
      </form>

      {!result && !error && !loading && (
        <section className="examples" aria-label="Example questions">
          <p>Try one of these:</p>
          <ul>
            {pickExamples(companies).map((ex) => (
              <li key={ex}>
                <button type="button" onClick={() => void ask(ex)}>
                  {ex}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {loading && <div className="reading" aria-live="polite">Searching the filings and checking citations</div>}

      {result && !loading && (
        <main className="result">
          <article className="answer" aria-live="polite">
            <h2 className="question-echo">{result.question}</h2>
            {result.refused ? (
              <div className="refusal">
                <p className="refusal-title">Not in the filings</p>
                <p>{REFUSAL_COPY[result.refusal_reason ?? ""] ?? "This question couldn't be answered from the filings."}</p>
              </div>
            ) : (
              <AnswerText text={result.answer} active={active} onCite={showSource} />
            )}
            <p className="meta">
              {filteredName && <>Searched {filteredName} only. </>}
              Answered in {(result.latency_ms / 1000).toFixed(1)} s by {result.model}
              {result.usage.input_tokens > 0 && <>, {result.usage.input_tokens + result.usage.output_tokens} tokens</>}
              {result.usage.cost_usd != null && <>, ${result.usage.cost_usd.toFixed(4)}</>}.
            </p>
          </article>

          {result.citations.length > 0 && (
            <aside className="sources" aria-label="Sources">
              <h2 className="sources-title">
                {result.citations.length === 1 ? "1 source" : `${result.citations.length} sources`}
              </h2>
              <ol>
                {result.citations.map((c) => {
                  const href = sourceHref(c);
                  return (
                    <li
                      key={c.number}
                      ref={(el) => {
                        slips.current[c.number] = el;
                      }}
                      className={`slip${active === c.number ? " is-active" : ""}`}
                      onMouseEnter={() => setActive(c.number)}
                    >
                      <div className="slip-head">
                        <span className="slip-number">{c.number}</span>
                        <div>
                          <p className="slip-company">{c.company_name}</p>
                          <p className="slip-doc">
                            {c.title}
                            {c.filed_on && <>, filed {formatDate(c.filed_on)}</>}
                          </p>
                        </div>
                        <span className="slip-page">p. {c.page}</span>
                      </div>
                      <blockquote className="slip-snippet">{c.snippet}</blockquote>
                      <p className="slip-foot">
                        <span>{DOC_TYPE[c.doc_type] ?? c.doc_type}</span>
                        {href ? (
                          <a href={href} target="_blank" rel="noreferrer">
                            Open page {c.page} of the PDF
                          </a>
                        ) : (
                          <span className="slip-file">{c.source_name}</span>
                        )}
                      </p>
                    </li>
                  );
                })}
              </ol>
            </aside>
          )}
        </main>
      )}

      <footer className="footnote">
        Answers quote filings and can still be wrong. Check the cited page before relying on a figure. Not investment advice.
      </footer>
    </div>
  );
}
