"""Chunking and de-duplication of fetched papers."""

from research_analyst.agents.retrieval import (
    Paper,
    chunk_papers,
    chunk_text,
    dedupe_papers,
)


def test_chunk_text_short_text_stays_whole():
    assert chunk_text("one short abstract") == ["one short abstract"]
    assert chunk_text("") == []


def test_chunk_text_splits_long_text_within_size_limit():
    text = " ".join(f"word{i}" for i in range(400))  # well over 700 chars
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Every word survives somewhere across the chunks.
    joined = " ".join(chunks)
    assert "word0" in joined and "word399" in joined


def test_chunk_papers_assigns_sequential_ids_and_keeps_linkage():
    papers = [
        Paper(id="arxiv:1", title="First", abstract="Alpha abstract text."),
        Paper(id="arxiv:2", title="Second", abstract="Beta abstract text."),
    ]
    passages = chunk_papers(papers)
    assert [p.id for p in passages] == ["P1", "P2"]
    assert passages[0].paper_id == "arxiv:1"
    assert passages[1].paper_title == "Second"


def test_dedupe_papers_drops_same_title_from_second_source():
    papers = [
        Paper(id="arxiv:1", title="Deep Learning for Cats", source="arxiv"),
        Paper(id="openalex:9", title="Deep learning for cats!", source="openalex"),
        Paper(id="openalex:10", title="A Different Paper", source="openalex"),
    ]
    unique = dedupe_papers(papers)
    assert [p.id for p in unique] == ["arxiv:1", "openalex:10"]
