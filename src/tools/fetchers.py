"""
================================================================================
FETCHERS MODULE: Real Content Retrieval for the RAG Pipeline
================================================================================

PURPOSE
-------
This module bridges the gap between planner steps (e.g., "Search for recent
advances in quantum computing") and real content that can be embedded and
stored in the vector store.

Without this module, research_node embeds the step *text itself* and stores it
as a chunk — which means the vector store only contains planner step strings,
not actual research knowledge. Retrieval then finds past step strings, not
useful information.

With this module, research_node fetches actual content (paper abstracts, web
pages) for each step, chunks and embeds that content, and stores it in
PGVector. Future queries then retrieve real knowledge.

DATA SOURCES
------------
1. TAVILY (primary): Purpose-built web search API for AI agents. Returns
   clean, structured results with titles, content, and URLs. Requires
   TAVILY_API_KEY in .env. Best quality for general research queries.

2. ARXIV (fallback): Free academic paper search. No API key required. Returns
   paper titles and abstracts. Best for scientific/academic queries.

Both are tried gracefully — if Tavily key is absent or the request fails,
the code falls back to ArXiv automatically.

ASYNC DESIGN
------------
Both fetchers use asyncio.to_thread() to wrap synchronous HTTP calls. This
keeps them non-blocking so the LangGraph event loop isn't stalled during
network I/O. The alternative (httpx async) would require an additional
dependency; asyncio.to_thread() works with stdlib urllib.
================================================================================
"""

import asyncio
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import logging
import os

logger = logging.getLogger(__name__)


async def fetch_arxiv(query: str, max_results: int = 3) -> list[dict]:
    """
    Fetch paper abstracts from the ArXiv API.

    Uses the ArXiv Atom feed API (no key required). Returns paper titles,
    abstracts, and URLs. The abstract is the "content" stored in PGVector —
    it's a dense, information-rich summary of what the paper covers.

    Args:
        query: The search query (e.g., "quantum computing error correction").
        max_results: How many papers to fetch (default 3).

    Returns:
        List of dicts with keys: title, content (abstract), url, source.
        Empty list if the request fails.
    """
    def _fetch():
        encoded = urllib.parse.quote(query)
        url = (
            f"http://export.arxiv.org/api/query"
            f"?search_query=all:{encoded}"
            f"&start=0&max_results={max_results}"
            f"&sortBy=relevance&sortOrder=descending"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "AutomatedResearchScientist/1.0"})
        with urllib.request.urlopen(req, timeout=15) as response:
            return response.read().decode("utf-8")

    try:
        xml_text = await asyncio.to_thread(_fetch)
        root = ET.fromstring(xml_text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}

        results = []
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", "", ns) or "").strip()
            abstract = (entry.findtext("atom:summary", "", ns) or "").strip()
            url = (entry.findtext("atom:id", "", ns) or "").strip()

            # Skip entries with empty content (malformed feed responses)
            if not abstract:
                continue

            # Clean up whitespace in abstracts (ArXiv uses newlines for formatting)
            abstract = " ".join(abstract.split())

            results.append({
                "title": title,
                "content": abstract,
                "url": url,
                "source": "arxiv",
            })

        logger.info(f"ArXiv: fetched {len(results)} papers for query='{query[:60]}'")
        return results

    except Exception as e:
        logger.warning(f"ArXiv fetch failed for query='{query[:60]}': {e}")
        return []


async def fetch_tavily(query: str, max_results: int = 3) -> list[dict]:
    """
    Fetch web search results via the Tavily API.

    Tavily is purpose-built for AI agents — it returns pre-cleaned content
    (no HTML, no ads, no boilerplate) which embeds much better than raw
    web scraping. It also handles query reformulation for better recall.

    Requires TAVILY_API_KEY in the environment. Returns empty list silently
    if the key is absent (callers fall back to ArXiv).

    Args:
        query: The search query.
        max_results: How many results to return (default 3).

    Returns:
        List of dicts with keys: title, content, url, source.
        Empty list if key is missing or request fails.
    """
    api_key = os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        logger.debug("TAVILY_API_KEY not set — skipping Tavily fetch")
        return []

    def _fetch():
        from tavily import TavilyClient
        client = TavilyClient(api_key=api_key)
        response = client.search(query, max_results=max_results, search_depth="basic")
        return response.get("results", [])

    try:
        raw = await asyncio.to_thread(_fetch)
        results = []
        for r in raw:
            content = r.get("content", "").strip()
            if not content:
                continue
            results.append({
                "title": r.get("title", ""),
                "content": content,
                "url": r.get("url", ""),
                "source": "tavily",
            })
        logger.info(f"Tavily: fetched {len(results)} results for query='{query[:60]}'")
        return results

    except Exception as e:
        logger.warning(f"Tavily fetch failed for query='{query[:60]}': {e}")
        return []


async def fetch_content(query: str, max_results: int = 3) -> list[dict]:
    """
    Fetch real content for a research query.

    Tries Tavily first (best quality, requires API key), then falls back to
    ArXiv (free, academic papers). If both fail, returns an empty list and
    the calling code uses heuristic fallback.

    This is the single entry point research_node should call — it doesn't
    need to know which source is being used.

    Args:
        query: The research step text or search query.
        max_results: Maximum number of sources to fetch.

    Returns:
        List of dicts with keys: title, content, url, source.
    """
    # Try Tavily first if API key is configured
    if os.getenv("TAVILY_API_KEY"):
        results = await fetch_tavily(query, max_results)
        if results:
            return results
        logger.info("Tavily returned no results — falling back to ArXiv")

    # Fall back to ArXiv (always available, no key needed)
    return await fetch_arxiv(query, max_results)
