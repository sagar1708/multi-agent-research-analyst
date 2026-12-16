"""Fetcher parsing, exercised offline through httpx mock transports."""

import httpx

from research_analyst.agents.retrieval import (
    fetch_arxiv,
    fetch_openalex,
    reconstruct_openalex_abstract,
)

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>  A Study of
       Testable Systems </title>
    <summary> This paper studies
       testable systems in depth. </summary>
    <published>2024-01-15T00:00:00Z</published>
    <author><name>Jane Doe</name></author>
    <author><name>John Roe</name></author>
  </entry>
</feed>
"""

OPENALEX_PAYLOAD = {
    "results": [
        {
            "id": "https://openalex.org/W123",
            "display_name": "Mocked OpenAlex Work",
            "publication_year": 2022,
            "doi": "https://doi.org/10.0000/example",
            "authorships": [{"author": {"display_name": "Alex Smith"}}],
            "abstract_inverted_index": {
                "Mocked": [0],
                "abstracts": [1],
                "work": [2],
            },
        }
    ]
}


def _transport(handler):
    return httpx.MockTransport(handler)


def test_fetch_arxiv_parses_atom_response():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "export.arxiv.org" in str(request.url)
        return httpx.Response(200, text=ARXIV_XML)

    papers = fetch_arxiv("testable systems", transport=_transport(handler))
    assert len(papers) == 1
    paper = papers[0]
    assert paper.id == "arxiv:2401.00001v1"
    assert paper.title == "A Study of Testable Systems"
    assert paper.authors == ["Jane Doe", "John Roe"]
    assert paper.year == 2024
    assert paper.abstract == "This paper studies testable systems in depth."
    assert paper.source == "arxiv"


def test_fetch_openalex_parses_json_response():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "api.openalex.org" in str(request.url)
        return httpx.Response(200, json=OPENALEX_PAYLOAD)

    papers = fetch_openalex("mocked", transport=_transport(handler))
    assert len(papers) == 1
    paper = papers[0]
    assert paper.id == "openalex:W123"
    assert paper.title == "Mocked OpenAlex Work"
    assert paper.authors == ["Alex Smith"]
    assert paper.year == 2022
    assert paper.abstract == "Mocked abstracts work"


def test_reconstruct_openalex_abstract_handles_missing_index():
    assert reconstruct_openalex_abstract(None) == ""
    assert reconstruct_openalex_abstract({}) == ""
