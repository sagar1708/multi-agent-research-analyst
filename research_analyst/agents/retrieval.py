"""Paper fetching and passage chunking.

Papers come from two free scholarly APIs:

- arXiv (https://export.arxiv.org/api/query), Atom XML responses.
- OpenAlex (https://api.openalex.org/works), JSON responses.

Both fetchers accept an optional httpx transport, which keeps them easy to
mock in tests - the test suite never touches the network. Fetched papers are
de-duplicated by title and then split into passages for hybrid search.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import httpx

ARXIV_API_URL = "https://export.arxiv.org/api/query"
OPENALEX_API_URL = "https://api.openalex.org/works"
HTTP_TIMEOUT_SECONDS = 30.0


@dataclass
class Paper:
    """One fetched paper, normalised across both sources."""

    id: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    source: str = ""  # "arxiv" or "openalex"
    url: str = ""


@dataclass
class Passage:
    """A chunk of one paper's abstract, the unit that gets ranked."""

    id: str  # sequential, like "P1" - this is what answers cite
    paper_id: str
    paper_title: str
    text: str
    source: str = ""
    score: float = 0.0


# --------------------------------------------------------------------------
# Fetchers
# --------------------------------------------------------------------------

def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element, name: str) -> str:
    for child in element:
        if _local_name(child.tag) == name:
            return (child.text or "").strip()
    return ""


def parse_arxiv_atom(xml_text: str) -> list[Paper]:
    """Parse an arXiv Atom response into papers."""
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root:
        if _local_name(entry.tag) != "entry":
            continue
        authors = []
        published = ""
        for child in entry:
            name = _local_name(child.tag)
            if name == "author":
                authors.append(_child_text(child, "name"))
            elif name == "published":
                published = (child.text or "").strip()
        raw_id = _child_text(entry, "id")
        short_id = raw_id.rstrip("/").rsplit("/", 1)[-1]
        year = int(published[:4]) if published[:4].isdigit() else None
        papers.append(
            Paper(
                id=f"arxiv:{short_id}",
                title=" ".join(_child_text(entry, "title").split()),
                authors=authors,
                year=year,
                abstract=" ".join(_child_text(entry, "summary").split()),
                source="arxiv",
                url=raw_id,
            )
        )
    return papers


def fetch_arxiv(
    query: str,
    max_results: int = 5,
    transport: httpx.BaseTransport | None = None,
) -> list[Paper]:
    """Search arXiv for a query and return parsed papers."""
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, transport=transport) as client:
        response = client.get(ARXIV_API_URL, params=params)
        response.raise_for_status()
    return parse_arxiv_atom(response.text)


def reconstruct_openalex_abstract(inverted: dict | None) -> str:
    """OpenAlex stores abstracts as word -> positions; rebuild the text."""
    if not inverted:
        return ""
    positioned = []
    for word, positions in inverted.items():
        for position in positions:
            positioned.append((position, word))
    positioned.sort()
    return " ".join(word for _, word in positioned)


def parse_openalex(payload: dict) -> list[Paper]:
    """Parse an OpenAlex works response into papers."""
    papers: list[Paper] = []
    for work in payload.get("results", []):
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in work.get("authorships", [])
        ]
        work_id = str(work.get("id", ""))
        papers.append(
            Paper(
                id=f"openalex:{work_id.rstrip('/').rsplit('/', 1)[-1]}",
                title=(work.get("display_name") or "").strip(),
                authors=[a for a in authors if a],
                year=work.get("publication_year"),
                abstract=reconstruct_openalex_abstract(
                    work.get("abstract_inverted_index")
                ),
                source="openalex",
                url=work.get("doi") or work_id,
            )
        )
    return papers


def fetch_openalex(
    query: str,
    max_results: int = 5,
    transport: httpx.BaseTransport | None = None,
) -> list[Paper]:
    """Search OpenAlex for a query and return parsed papers."""
    params = {"search": query, "per-page": max_results}
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, transport=transport) as client:
        response = client.get(OPENALEX_API_URL, params=params)
        response.raise_for_status()
    return parse_openalex(response.json())


def live_paper_source(question: str, max_results: int = 10) -> list[Paper]:
    """Default paper source: query both APIs, tolerate one of them failing."""
    papers: list[Paper] = []
    half = max(1, max_results // 2)
    for fetcher in (fetch_arxiv, fetch_openalex):
        try:
            papers.extend(fetcher(question, max_results=half))
        except Exception:
            # One source being down should not sink the whole run.
            continue
    return papers


# --------------------------------------------------------------------------
# De-duplication and chunking
# --------------------------------------------------------------------------

def _normalise_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def dedupe_papers(papers: list[Paper]) -> list[Paper]:
    """Drop later papers whose normalised title matches an earlier one."""
    seen: set[str] = set()
    unique: list[Paper] = []
    for paper in papers:
        key = _normalise_title(paper.title)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(paper)
    return unique


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks, preferring word boundaries."""
    text = " ".join(text.split())
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_papers(papers: list[Paper]) -> list[Passage]:
    """Turn every paper's abstract into sequentially numbered passages."""
    passages: list[Passage] = []
    counter = 0
    for paper in papers:
        body = paper.abstract or paper.title
        for piece in chunk_text(body):
            counter += 1
            passages.append(
                Passage(
                    id=f"P{counter}",
                    paper_id=paper.id,
                    paper_title=paper.title,
                    text=piece,
                    source=paper.source,
                )
            )
    return passages
