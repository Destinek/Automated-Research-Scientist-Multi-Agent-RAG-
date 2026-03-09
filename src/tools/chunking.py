"""
================================================================================
CHUNKING MODULE: Text Splitting & Chunk Preparation for RAG Pipelines
================================================================================

WHY CHUNKING MATTERS
--------------------
Embedding models like all-MiniLM-L6-v2 have a maximum input length (256 tokens,
roughly 500 characters). If you feed them a 5,000-character document, they
silently truncate it — the model only "sees" the first ~500 characters, and
everything after that is LOST.

Chunking solves this by splitting long documents into smaller pieces BEFORE
embedding. Each chunk is short enough to fit the model's window, so no
information is lost. Later, when searching, we can retrieve individual chunks
that are relevant to the query — we don't need the entire document.


WHY RecursiveCharacterTextSplitter?
-----------------------------------
There are many ways to split text:

1. NAIVE FIXED-SIZE: Split every N characters regardless of content.
   Problem: You'll cut mid-sentence, mid-word, or mid-thought. The resulting
   chunks are semantically incoherent, which degrades embedding quality.

2. SENTENCE-BASED: Split on sentence boundaries (periods).
   Problem: Single sentences are often too short to carry enough context.
   And some "sentences" span multiple paragraphs.

3. RECURSIVE (what we use): Try the biggest natural boundary first (paragraph
   breaks "\n\n"), then fall back to smaller boundaries ("\n", ". ", " ") if
   the chunk is still too long. This produces chunks that respect document
   structure — paragraph boundaries when possible, sentence boundaries when
   necessary.

   The "recursive" name comes from the strategy: it recursively tries each
   separator in order until the chunks are small enough.


WHY chunk_size=500 AND chunk_overlap=50?
-----------------------------------------
chunk_size=500 (characters):
    all-MiniLM-L6-v2 has a max sequence length of 256 tokens. In English,
    1 token ≈ 4 characters, so 256 tokens ≈ 1024 characters. We use 500 (not
    1024) to leave headroom and because shorter chunks tend to produce more
    focused embeddings — a 500-char chunk usually covers one coherent idea,
    while a 1024-char chunk might mix multiple topics.

    # DECISION: 500 chars is a widely-used default in production RAG systems.
    # Going smaller (200-300) increases the number of chunks and retrieval
    # precision but loses context. Going larger (800-1000) risks mixing topics
    # in a single embedding. 500 is the sweet spot for general-purpose use.

chunk_overlap=50 (characters):
    When you split text into chunks, the boundary between two adjacent chunks
    is an arbitrary cut point. A sentence that spans the boundary would be
    split across two chunks, and neither chunk would have the complete sentence.

    Overlap solves this: the last 50 characters of chunk N are duplicated as
    the first 50 characters of chunk N+1. This means boundary sentences appear
    in both chunks, so a search query that matches that sentence will find at
    least one of them.

    50 characters ≈ 8-10 words, which is roughly one sentence fragment. This
    is enough to capture boundary context without excessive duplication.

================================================================================
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default splitter configuration
# ---------------------------------------------------------------------------
# These are module-level defaults. All public functions accept optional
# overrides via parameters, so callers can customize without changing this file.
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50

# The separator hierarchy: try paragraph breaks first, then line breaks,
# then sentence endings, then word boundaries, and finally character-by-character.
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _get_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
):
    """
    Create a RecursiveCharacterTextSplitter with the given configuration.

    We create a new splitter instance each time (rather than caching) because
    chunk_size and chunk_overlap may vary per call. The splitter itself is
    lightweight — it's just configuration, not a model.
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        raise ImportError(
            "langchain-text-splitters is required for chunking. "
            "Install it with: pip install langchain-text-splitters"
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        length_function=len,
    )


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split a single document into chunks suitable for embedding.

    This is the simplest entry point: give it text, get back a list of
    chunk strings. Each chunk is at most chunk_size characters long, with
    chunk_overlap characters shared between adjacent chunks.

    Args:
        text: The document text to split.
        chunk_size: Maximum characters per chunk (default 500).
        chunk_overlap: Characters shared between adjacent chunks (default 50).

    Returns:
        List of text chunks. If the input is shorter than chunk_size,
        returns a single-element list containing the original text.

    Example:
        >>> chunks = chunk_text("A very long research paper...")
        >>> len(chunks)
        12
        >>> all(len(c) <= 500 for c in chunks)
        True
    """
    if not text or not text.strip():
        return []

    splitter = _get_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_text(text)
    logger.debug(f"Split text ({len(text)} chars) into {len(chunks)} chunks")
    return chunks


def chunk_texts(
    texts: list[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split multiple documents into chunks, preserving source traceability.

    When you have multiple research findings and need to chunk them all,
    this function tracks which chunk came from which source document.
    This is important for citation: when you retrieve a chunk later, you
    need to know which original document it came from.

    Args:
        texts: List of document strings to split.
        chunk_size: Maximum characters per chunk (default 500).
        chunk_overlap: Characters shared between adjacent chunks (default 50).

    Returns:
        List of dicts, each with:
        - "content" (str): The chunk text
        - "source_index" (int): Index of the source document in the input list
        - "chunk_index" (int): Position of this chunk within its source document

    Example:
        >>> results = chunk_texts(["Long doc A...", "Long doc B..."])
        >>> results[0]
        {"content": "First chunk of doc A...", "source_index": 0, "chunk_index": 0}
    """
    splitter = _get_splitter(chunk_size, chunk_overlap)
    all_chunks = []

    for source_idx, text in enumerate(texts):
        if not text or not text.strip():
            continue
        chunks = splitter.split_text(text)
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append({
                "content": chunk,
                "source_index": source_idx,
                "chunk_index": chunk_idx,
            })

    logger.debug(f"Split {len(texts)} documents into {len(all_chunks)} total chunks")
    return all_chunks


def chunk_and_embed(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split text into chunks AND embed each chunk in one step.

    This is a convenience function that combines chunking (this module) with
    embedding (src/tools/embeddings.py). It produces dicts that are ready to
    be passed directly to vector_store.store_chunks().

    The pipeline flow is:
        Raw text → chunk_and_embed() → store_chunks() → PGVector

    Args:
        text: The document text to split and embed.
        chunk_size: Maximum characters per chunk (default 500).
        chunk_overlap: Characters shared between adjacent chunks (default 50).

    Returns:
        List of dicts, each with:
        - "content" (str): The chunk text
        - "embedding" (list[float]): 384-dimensional vector for this chunk

        Ready for vector_store.store_chunks().

    Raises:
        ImportError: If sentence-transformers is not installed.
    """
    from src.tools.embeddings import embed_texts

    chunks = chunk_text(text, chunk_size, chunk_overlap)
    if not chunks:
        return []

    # Batch-embed all chunks at once (more efficient than embedding one by one)
    embeddings = embed_texts(chunks)

    result = []
    for chunk, embedding in zip(chunks, embeddings):
        result.append({
            "content": chunk,
            "embedding": embedding,
        })

    logger.debug(f"Chunked and embedded: {len(result)} chunks from {len(text)} chars")
    return result


def is_available() -> bool:
    """
    Check whether the chunking system can be used.

    Returns False if langchain-text-splitters is not installed.
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: F401
        return True
    except ImportError:
        return False
