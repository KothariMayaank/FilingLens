export type Citation = {
  number: number;
  chunk_id: string;
  doc_id: string;
  company: string;
  company_name: string;
  title: string;
  doc_type: string;
  filed_on: string | null;
  page: number;
  source_url: string | null;
  source_name: string;
  snippet: string;
};

export type AskResponse = {
  question: string;
  answer: string;
  citations: Citation[];
  refused: boolean;
  refusal_reason: string | null;
  company_filter: string | null;
  model: string;
  latency_ms: number;
  usage: { input_tokens: number; output_tokens: number; cost_usd: number | null };
};

export type Company = { symbol: string; name: string; documents: number; chunks: number };

export type Stats = { companies: number; documents: number; chunks: number; pages: number };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...init, headers: { "content-type": "application/json", ...init?.headers } });
  if (!response.ok) {
    let detail = `The server returned ${response.status}.`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = "Questions need between 3 and 500 characters.";
    } catch {
      /* keep the generic message */
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export const api = {
  ask: (question: string, company: string | null) =>
    request<AskResponse>("/api/ask", { method: "POST", body: JSON.stringify({ question, company }) }),
  companies: () => request<Company[]>("/api/companies"),
  stats: () => request<Stats>("/api/stats"),
};

export const REFUSAL_COPY: Record<string, string> = {
  insufficient_evidence: "The indexed filings don't contain this. FilingLens only answers from what the documents say.",
  no_valid_citations: "An answer came back without a citation to a filing, so it was withheld.",
  no_relevant_documents: "No indexed filing matched this question.",
};

export function sourceHref(citation: Citation): string | null {
  return citation.source_url ? `${citation.source_url}#page=${citation.page}` : null;
}
