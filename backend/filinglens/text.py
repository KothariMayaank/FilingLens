"""PDF text extraction, cleanup, tokenisation and page-aware chunking."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

STOPWORDS = frozenset(
    """a an the of in on for to and or is are was were be been being by with as at from that this these those
    which what how did does do done its it their his her who whom when where why than then into over per vs
    about any all also can could should would will shall may might has have had not no yes our we you your
    they them there here so such if but i me my much many tell give show please s""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
_SPACES = re.compile(r"[ \t   ]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"'])")


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokens. "1,482.6" becomes ["1482", "6"], the same for query and corpus."""
    text = _DIGIT_COMMA.sub("", text.lower())
    tokens = _TOKEN.findall(text)
    if keep_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def normalize_page(text: str) -> list[str]:
    """Return the cleaned, non-empty lines of one page."""
    text = unicodedata.normalize("NFKC", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = (_SPACES.sub(" ", line).strip() for line in text.splitlines())
    return [line for line in lines if line]


def _line_signature(line: str) -> str:
    # Page numbers differ between pages, so digits are masked in short lines ("Page 3" matches
    # "Page 4"). Longer lines must repeat exactly, so body text that differs only in its
    # figures (table rows, "Revenue for Q1 was ...") is never mistaken for a running header.
    line = line.lower()
    if len(line) <= 40:
        return re.sub(r"\d+", "#", line)
    return re.sub(r"\bpage \d+", "page #", line)  # long footers that carry a page number


def strip_repeated_lines(pages: list[list[str]], min_ratio: float = 0.6, min_pages: int = 2) -> list[list[str]]:
    """Drop running headers and footers: short lines that recur on most pages of a document."""
    if len(pages) < min_pages:
        return pages
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({_line_signature(line) for line in lines if len(line) <= 120})
    threshold = max(min_pages, int(len(pages) * min_ratio + 0.5))
    repeated = {sig for sig, n in counts.items() if n >= threshold}
    return [[line for line in lines if _line_signature(line) not in repeated] for lines in pages]


_TERMINAL = (".", "!", "?", ":", ";", ",")


def join_lines(lines: list[str]) -> str:
    """Join a page's lines into running text, ending headings with a full stop.

    A heading ("Corporate governance") has no closing punctuation, so plain joining glues it to
    the first sentence below it. A line is treated as a heading when it is short (at most 8 words
    and well under a full-width line on that page), has no terminal punctuation, and the next line
    starts with a capital letter or digit. Wrapped body lines are long, so they are left alone.
    """
    if not lines:
        return ""
    lengths = sorted(len(line) for line in lines)
    typical = lengths[int(len(lengths) * 0.9)] if len(lines) >= 3 else max(lengths)  # a full-width line
    out = []
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        is_heading = (
            nxt
            and not line.rstrip("\"'”’)]").endswith(_TERMINAL)
            and len(line.split()) <= 8
            and len(line) < 0.6 * typical
            and (nxt[:1].isupper() or nxt[:1].isdigit())
        )
        out.append(line + "." if is_heading else line)
    return " ".join(out)


def clean_pages(raw_pages: list[str]) -> list[str]:
    pages = strip_repeated_lines([normalize_page(p) for p in raw_pages])
    return [join_lines(lines) for lines in pages]


def extract_pdf_pages(path: str | Path) -> list[str]:
    """Extract cleaned text for every page. Pages with no text (scans) come back as empty strings."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    raw = []
    for page in reader.pages:
        try:
            raw.append(page.extract_text() or "")
        except Exception:  # a single malformed page should not sink the whole filing
            raw.append("")
    return clean_pages(raw)


def chunk_text(text: str, size: int = 250, overlap: int = 40) -> list[str]:
    """Split one page into windows of about `size` words, cutting at sentence boundaries where possible.

    Consecutive windows share roughly `overlap` words so a fact that straddles a boundary
    is still whole in at least one chunk.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    overlap = max(0, min(overlap, size // 2))

    units: list[str] = []
    for sentence in split_sentences(text):
        words = sentence.split()
        if len(words) <= size:
            units.append(sentence)
            continue
        step = size - overlap
        for start in range(0, len(words), step):
            units.append(" ".join(words[start : start + size]))
            if start + size >= len(words):
                break

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        unit_len = len(unit.split())
        if current and current_len + unit_len > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            tail_len = 0
            for previous in reversed(current):
                previous_len = len(previous.split())
                if tail_len + previous_len > overlap:
                    break
                tail.insert(0, previous)
                tail_len += previous_len
            current, current_len = tail, tail_len
        current.append(unit)
        current_len += unit_len
    if current:
        last = " ".join(current)
        if not chunks or last != chunks[-1]:
            chunks.append(last)
    return chunks


def chunk_pages(pages: list[str], size: int = 250, overlap: int = 40) -> list[tuple[int, int, str]]:
    """Chunk every page independently. Returns (page_number, ordinal_within_page, text)."""
    out: list[tuple[int, int, str]] = []
    for page_number, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        for ordinal, chunk in enumerate(chunk_text(text, size, overlap)):
            out.append((page_number, ordinal, chunk))
    return out


def context_header(company_name: str, company: str, title: str, filed_on: str | None, page: int) -> str:
    """Short header prepended to each chunk before indexing.

    A chunk that says "Revenue grew 12%" is useless to a retriever unless it knows which
    company and which filing it came from. This is evaluated as an on/off knob in the grid.
    """
    date = f", filed {filed_on}" if filed_on else ""
    return f"{company_name} ({company}) | {title}{date} | page {page}"
