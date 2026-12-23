"""Generate the synthetic demo corpus and its evaluation questions.

Three FICTIONAL companies, each with an annual report (6 pages) and two quarterly results
releases (2 pages each). Every figure is invented. The corpus exists so the full pipeline
(ingest, retrieve, answer, evaluate) runs offline, in tests and in CI, with known ground
truth. Real results for your resume must come from real filings and your own questions.

Usage: python scripts/make_demo_corpus.py  (needs reportlab: pip install reportlab)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "demo"
QUESTIONS = ROOT / "eval" / "demo_questions.jsonl"
DISCLAIMER = "SYNTHETIC DEMO DOCUMENT: fictional company and figures, generated for testing FilingLens."

COMPANIES = [
    {
        "symbol": "DSSL",
        "name": "Deccan Software Services Ltd",
        "short": "Deccan Software",
        "city": "Bengaluru",
        "business": "IT services and digital engineering",
        "chairman": "Ananya Rao",
        "ceo": "Vikram Hegde",
        "auditor": "Mehta Iyer & Associates LLP",
        "agm": "August 21, 2025",
        "fy25": {"revenue": "5,842.3", "growth": "11.4", "ebitda": "1,226.9", "margin": "21.0", "pat": "812.5",
                 "eps": "38.6", "dividend": "14.0", "capex": "310.0"},
        "segments": [("Banking and financial services clients", "41"), ("Manufacturing and engineering services", "27"),
                     ("Retail and consumer", "19"), ("Healthcare and life sciences", "13")],
        "top_segment": "Banking and financial services",
        "employees": "38,450",
        "scope12": "21,300",
        "water": "0.42",
        "risks": ["client concentration, with the top ten clients contributing 46 percent of revenue",
                  "wage inflation and employee attrition, which stood at 14.8 percent for the year",
                  "currency volatility, since 72 percent of revenue is billed in US dollars"],
        "q1": {"revenue": "1,512.7", "yoy": "9.8", "margin": "20.4", "pat": "205.1",
               "highlight": "signed three large deals with a combined total contract value of USD 410 million",
               "outlook": "expects revenue growth of 9 to 11 percent in constant currency for FY26"},
        "q2": {"revenue": "1,588.4", "yoy": "10.9", "margin": "21.6", "pat": "224.8",
               "highlight": "crossed 50 active clients that each contribute more than USD 5 million a year",
               "outlook": "raised its FY26 revenue growth guidance to 10 to 12 percent in constant currency"},
    },
    {
        "symbol": "KAVTEX",
        "name": "Kaveri Textiles Ltd",
        "short": "Kaveri Textiles",
        "city": "Mysuru",
        "business": "cotton yarn, fabrics and home textiles",
        "chairman": "Raghunath Shetty",
        "ceo": "Meera Krishnan",
        "auditor": "Bhat Kulkarni & Co",
        "agm": "September 12, 2025",
        "fy25": {"revenue": "2,316.8", "growth": "6.2", "ebitda": "301.2", "margin": "13.0", "pat": "118.4",
                 "eps": "22.1", "dividend": "4.5", "capex": "185.0"},
        "segments": [("Home textiles", "46"), ("Cotton yarn", "34"), ("Fabrics", "20")],
        "top_segment": "Home textiles",
        "employees": "12,870",
        "scope12": "148,600",
        "water": "19.6",
        "risks": ["volatility in raw cotton prices, which account for about 58 percent of material costs",
                  "dependence on exports to the United States and Europe, which make up 63 percent of revenue",
                  "changes to export incentive schemes and anti-dumping duties"],
        "q1": {"revenue": "561.2", "yoy": "4.1", "margin": "11.8", "pat": "24.6",
               "highlight": "commissioned a new 40,000-spindle unit at Nanjangud",
               "outlook": "expects margins to improve in the second half as cotton prices ease"},
        "q2": {"revenue": "604.9", "yoy": "8.7", "margin": "13.4", "pat": "33.9",
               "highlight": "won a three-year supply contract with a European home-furnishings retailer worth Rs 640 crore",
               "outlook": "targets an EBITDA margin of 14 percent for FY26"},
    },
    {
        "symbol": "MALPOW",
        "name": "Malnad Power and Utilities Ltd",
        "short": "Malnad Power",
        "city": "Shivamogga",
        "business": "power generation and distribution",
        "chairman": "Suresh Gowda",
        "ceo": "Farah Siddiqui",
        "auditor": "Narayan Pai & Partners",
        "agm": "July 30, 2025",
        "fy25": {"revenue": "9,104.6", "growth": "8.9", "ebitda": "2,640.3", "margin": "29.0", "pat": "1,047.2",
                 "eps": "26.4", "dividend": "9.0", "capex": "2,450.0"},
        "segments": [("Thermal generation", "52"), ("Renewable generation", "31"), ("Distribution", "17")],
        "top_segment": "Thermal generation",
        "employees": "6,240",
        "scope12": "8,920,000",
        "water": "61.3",
        "risks": ["regulatory risk from tariff orders issued by state electricity regulators",
                  "fuel supply and price risk for imported and domestic coal",
                  "delays in receivables from state distribution utilities"],
        "q1": {"revenue": "2,388.5", "yoy": "7.2", "margin": "28.1", "pat": "268.0",
               "highlight": "commissioned 300 MW of solar capacity in Chitradurga",
               "outlook": "plans to add 1,200 MW of renewable capacity by March 2027"},
        "q2": {"revenue": "2,214.0", "yoy": "5.5", "margin": "30.2", "pat": "251.3",
               "highlight": "reached plant availability of 91 percent at its thermal stations",
               "outlook": "expects renewable generation to reach 40 percent of its portfolio by FY28"},
    },
]


def _write_pdf(path: Path, company: dict, title: str, pages: list[list[str]]) -> None:
    styles = getSampleStyleSheet()
    body, heading = styles["BodyText"], styles["Heading2"]

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.drawString(18 * mm, 287 * mm, f"{company['name']} | {title}")
        canvas.drawString(18 * mm, 10 * mm, DISCLAIMER)
        canvas.drawRightString(192 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    story = []
    for index, page in enumerate(pages):
        story.append(Paragraph(page[0], heading))
        story.append(Spacer(1, 4 * mm))
        for paragraph in page[1:]:
            story.append(Paragraph(paragraph, body))
            story.append(Spacer(1, 3 * mm))
        if index < len(pages) - 1:
            story.append(PageBreak())
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title, author=company["name"],
                            topMargin=20 * mm, bottomMargin=18 * mm, leftMargin=18 * mm, rightMargin=18 * mm)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


def annual_report(c: dict) -> list[list[str]]:
    f = c["fy25"]
    segs = "; ".join(f"{name} contributed {share} percent of revenue" for name, share in c["segments"])
    risks = "".join(f" The {i} risk is {risk}." for i, risk in zip(["first", "second", "third"], c["risks"]))
    return [
        ["Chairman's message",
         f"Dear shareholders, FY2024-25 was a year in which {c['name']} strengthened its position in {c['business']}. "
         f"We invested in capacity, in our people and in technology, while keeping a conservative balance sheet.",
         "Our strategy rests on three priorities: deepening relationships with our largest customers, improving "
         "operating efficiency, and building businesses that will matter over the next decade. I thank our employees, "
         "customers and shareholders for their continued trust.",
         f"{c['chairman']}, Chairman, {c['city']}"],
        ["Financial highlights for FY2024-25 (FY25)",
         f"Revenue from operations for FY25 was Rs {f['revenue']} crore, an increase of {f['growth']} percent over FY24.",
         f"EBITDA for FY25 was Rs {f['ebitda']} crore, and the EBITDA margin was {f['margin']} percent.",
         f"Profit after tax (PAT) for FY25 was Rs {f['pat']} crore. Basic earnings per share (EPS) was Rs {f['eps']}.",
         f"Capital expenditure during FY25 was Rs {f['capex']} crore, funded entirely from internal accruals."],
        ["Management discussion and analysis: segment performance",
         f"Segment mix in FY25: {segs}.",
         f"{c['top_segment']} remained the largest segment by revenue in FY25 and grew faster than the company as a whole.",
         "Management expects the segment mix to stay broadly stable over the next two years."],
        ["Risk management",
         f"The Board's Risk Management Committee reviews the company's principal risks every quarter.{risks}",
         "Each risk has a named owner, documented mitigations and early-warning indicators reported to the committee."],
        ["Sustainability and people",
         f"At the end of FY25 the company had {c['employees']} employees on its rolls.",
         f"Scope 1 and Scope 2 greenhouse gas emissions for FY25 were {c['scope12']} tonnes of CO2 equivalent.",
         f"Water consumption in FY25 was {c['water']} million cubic metres.",
         "The company publishes a Business Responsibility and Sustainability Report as part of this annual report."],
        ["Corporate governance and shareholder information",
         f"The Board has recommended a final dividend of Rs {f['dividend']} per equity share for FY25, subject to shareholder approval.",
         f"{c['auditor']} are the statutory auditors of the company.",
         f"The Annual General Meeting will be held on {c['agm']} through video conferencing.",
         f"{c['chairman']} is the Chairman of the Board and {c['ceo']} is the Managing Director and Chief Executive Officer."],
    ]


def results_release(c: dict, quarter: str) -> list[list[str]]:
    q = c[quarter.lower()]
    label, ended = ("Q1 FY26", "June 30, 2025") if quarter == "Q1" else ("Q2 FY26", "September 30, 2025")
    return [
        [f"{c['name']} announces {label} results",
         f"{c['city']}: {c['name']} today announced its financial results for {label}, the quarter ended {ended}.",
         f"Revenue from operations for {label} was Rs {q['revenue']} crore, up {q['yoy']} percent year on year.",
         f"EBITDA margin for {label} was {q['margin']} percent. Profit after tax for {label} was Rs {q['pat']} crore.",
         f"During the quarter the company {q['highlight']}."],
        [f"{label}: management commentary and outlook",
         f"{c['ceo']}, Managing Director and CEO, said: \"We are pleased with our execution this quarter and with the "
         f"momentum across our businesses.\"",
         f"Outlook: after {label}, the company {q['outlook']}.",
         "This release contains forward-looking statements that involve risks and uncertainties."],
    ]


def questions_for(c: dict) -> list[dict]:
    s, n, f, sym = c["short"], c["name"], c["fy25"], c["symbol"]
    ar, q1, q2 = f"{sym}_annual_report_FY25.pdf", f"{sym}_Q1FY26_results.pdf", f"{sym}_Q2FY26_results.pdf"

    def q(qid, text, source, page, must, tags):
        return {"id": f"{sym}-{qid}", "question": text, "answerable": True, "company": sym,
                "evidence": [{"source": source, "page": page}], "must_contain": must, "tags": tags}

    return [
        q("rev-fy25", f"What was {s}'s revenue from operations in FY25?", ar, 2, [f["revenue"]], ["numeric", "annual"]),
        q("pat-fy25", f"What profit after tax did {n} report for FY2024-25?", ar, 2, [f["pat"]], ["numeric", "annual"]),
        q("eps-fy25", f"What was the basic EPS of {s} for FY25?", ar, 2, [f["eps"]], ["numeric", "annual"]),
        q("div-fy25", f"What final dividend per share did the board of {s} recommend for FY25?", ar, 6, [f["dividend"]], ["numeric", "governance"]),
        q("auditor", f"Who are the statutory auditors of {s}?", ar, 6, [c["auditor"].split()[0]], ["governance"]),
        q("agm", f"When is {s}'s annual general meeting?", ar, 6, [c["agm"].split(",")[0]], ["governance"]),
        q("segment", f"Which segment was the largest by revenue for {s} in FY25?", ar, 3, [c["top_segment"].split()[0]], ["segment"]),
        q("risk", f"What risks has {s} identified in its risk management section?", ar, 4, [], ["qualitative"]),
        q("employees", f"How many employees did {s} have at the end of FY25?", ar, 5, [c["employees"]], ["numeric", "esg"]),
        q("emissions", f"What were {s}'s Scope 1 and 2 emissions in FY25?", ar, 5, [c["scope12"]], ["numeric", "esg"]),
        q("rev-q1", f"How much revenue did {s} report in Q1 FY26?", q1, 1, [c["q1"]["revenue"]], ["numeric", "quarterly"]),
        q("margin-q2", f"What was {s}'s EBITDA margin in Q2 FY26?", q2, 1, [c["q2"]["margin"]], ["numeric", "quarterly"]),
        q("pat-q2", f"How much did {s} earn after tax in the quarter ended September 30, 2025?", q2, 1, [c["q2"]["pat"]], ["numeric", "quarterly", "paraphrase"]),
        q("outlook-q2", f"What outlook did {s} give after its Q2 FY26 results?", q2, 2, [], ["qualitative", "quarterly"]),
        q("ceo", f"Who is the chief executive of {s}?", ar, 6, [c["ceo"].split()[-1]], ["governance"]),
    ]


UNANSWERABLE = [
    ("u-old-year", "What was Deccan Software's revenue in FY2019?"),
    ("u-q3", "What were Malnad Power's Q3 FY26 results?"),
    ("u-salary", "What salary does Kaveri Textiles pay its chief executive?"),
    ("u-not-indexed", "What was Infosys's net profit last quarter?"),
    ("u-patents", "How many patents does Deccan Software hold?"),
    ("u-target", "What is the analyst share price target for Kaveri Textiles?"),
    ("u-split", "Did Malnad Power announce a stock split?"),
    ("u-attrition-old", "What was Deccan Software's attrition rate in FY2021?"),
    ("u-buyback", "Has Kaveri Textiles announced a share buyback?"),
    ("u-debt-rating", "What credit rating does Malnad Power hold from CRISIL?"),
]


def main() -> None:
    if CORPUS.exists():
        shutil.rmtree(CORPUS)
    questions: list[dict] = []
    for c in COMPANIES:
        folder = CORPUS / c["symbol"]
        folder.mkdir(parents=True)
        (folder / "company.json").write_text(json.dumps({"name": c["name"]}, indent=2) + "\n")
        docs = [
            (f"{c['symbol']}_annual_report_FY25.pdf", "Annual Report FY2024-25", "annual_report", "2025-07-05", annual_report(c)),
            (f"{c['symbol']}_Q1FY26_results.pdf", "Q1 FY26 results press release", "results", "2025-07-24", results_release(c, "Q1")),
            (f"{c['symbol']}_Q2FY26_results.pdf", "Q2 FY26 results press release", "results", "2025-10-23", results_release(c, "Q2")),
        ]
        for filename, title, doc_type, filed_on, pages in docs:
            _write_pdf(folder / filename, c, title, pages)
            (folder / filename).with_suffix(".json").write_text(
                json.dumps({"title": title, "doc_type": doc_type, "filed_on": filed_on}, indent=2) + "\n"
            )
        questions += questions_for(c)
    questions += [{"id": qid, "question": text, "answerable": False, "tags": ["unanswerable"]} for qid, text in UNANSWERABLE]
    QUESTIONS.parent.mkdir(parents=True, exist_ok=True)
    QUESTIONS.write_text("".join(json.dumps(q) + "\n" for q in questions))
    print(f"wrote {sum(1 for _ in CORPUS.rglob('*.pdf'))} PDFs to {CORPUS} and {len(questions)} questions to {QUESTIONS}")


if __name__ == "__main__":
    main()
