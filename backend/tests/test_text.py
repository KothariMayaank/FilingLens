from filinglens.text import chunk_pages, chunk_text, clean_pages, split_sentences, strip_repeated_lines, tokenize


def test_tokenize_keeps_numbers_comparable_between_query_and_corpus():
    assert tokenize("Revenue was Rs 1,482.6 crore in Q2 FY26") == ["revenue", "rs", "1482", "6", "crore", "q2", "fy26"]
    assert tokenize("1,482.6") == tokenize("1482.6")


def test_tokenize_drops_stopwords_unless_asked():
    assert "the" not in tokenize("the revenue")
    assert "the" in tokenize("the revenue", keep_stopwords=True)


def test_split_sentences_on_terminal_punctuation():
    assert split_sentences("Revenue rose. Margins fell! Why? 2025 was good.") == [
        "Revenue rose.", "Margins fell!", "Why?", "2025 was good."
    ]


def test_running_headers_and_page_numbers_are_removed():
    body = "Revenue from operations for the period was Rs {} crore"
    pages = [["Acme Ltd | Annual Report", body.format(i * 7), f"Page {i}"] for i in range(1, 6)]
    cleaned = strip_repeated_lines(pages)
    # Short footer with a changing page number goes; a long body line that differs only in its figure stays.
    assert cleaned == [[body.format(i * 7)] for i in range(1, 6)]


def test_clean_pages_joins_hyphenated_line_breaks():
    assert clean_pages(["profit-\nability improved"]) == ["profitability improved"]


def test_chunks_respect_size_and_overlap():
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(40)]
    chunks = chunk_text(" ".join(sentences), size=50, overlap=14)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 50 for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.split(".")[-2] in current  # last sentence of a chunk opens the next one


def test_very_long_sentence_is_split_by_words():
    chunks = chunk_text(" ".join(["word"] * 1000), size=100, overlap=20)
    assert all(len(c.split()) <= 100 for c in chunks)
    assert sum(len(c.split()) for c in chunks) >= 1000


def test_chunks_never_cross_pages_and_skip_blank_pages():
    pages = ["First page text. " * 30, "", "Third page text. " * 5]
    chunks = chunk_pages(pages, size=40, overlap=8)
    assert {page for page, _, _ in chunks} == {1, 3}
    assert all("Third" not in text for page, _, text in chunks if page == 1)
    assert [o for p, o, _ in chunks if p == 1] == list(range(len([1 for p, _, _ in chunks if p == 1])))
