"""
================================================================================
EMBEDDINGS MODULE: Local Text Embedding via HuggingFace sentence-transformers
================================================================================

WHAT IS AN EMBEDDING?
---------------------
An embedding is a way to convert text (words, sentences, paragraphs) into a
fixed-size list of numbers (a "vector"). For example:

    "machine learning" → [0.23, -0.41, 0.87, ..., 0.12]  (384 numbers)

The key insight is that texts with SIMILAR MEANINGS end up with SIMILAR vectors.
So "machine learning" and "deep learning" would produce vectors that point in
nearly the same direction, while "machine learning" and "banana recipe" would
produce vectors pointing in very different directions.

This property is what makes embeddings useful for search: instead of matching
exact keywords (like CTRL+F), we can find text that is semantically related
even if it uses completely different words.


WHY all-MiniLM-L6-v2 SPECIFICALLY?
-----------------------------------
We chose this model because it hits a sweet spot for this project:

1. QUALITY: Scores well on the MTEB benchmark (Massive Text Embedding Benchmark),
   which tests how well embeddings capture semantic similarity across many tasks.

2. SPEED: Only 22M parameters (vs. 110M for larger models like all-mpnet-base-v2).
   Embeds text in ~5ms per sentence on a CPU — fast enough for real-time use.

3. DIMENSION: Outputs 384-dimensional vectors. This is compact enough to store
   efficiently in PostgreSQL (via PGVector) while still capturing rich semantic
   information. Larger models output 768 or 1024 dimensions, which use more
   storage and are slower to compare, with diminishing quality returns.

4. LICENSE: Apache 2.0 — free for commercial and personal use.

5. ECOSYSTEM: Most widely used sentence-transformer model. Extensive documentation,
   community support, and well-tested in production RAG systems.


WHAT DOES "384 DIMENSIONS" MEAN IN PRACTICAL TERMS?
----------------------------------------------------
Think of dimensions as "features" the model learned to pay attention to during
training. Each of the 384 numbers in the output vector represents how strongly
the input text relates to some learned concept. These concepts are NOT
human-readable (they're not things like "is about sports" or "contains numbers").
Instead, they're abstract patterns the model discovered by reading millions of
text pairs during training.

The practical impact:
- 384 floats × 4 bytes each = ~1.5 KB per embedding (very storage-friendly)
- Comparing two embeddings (cosine similarity) is just 384 multiplications +
  additions — fast even without GPU
- The pgvector column type is declared as vector(384) to match this dimension


LOCAL INFERENCE vs. HOSTED API
------------------------------
There are two ways to generate embeddings:

1. LOCAL (what we do here): Download the model weights (~90MB) once, then run
   inference on your own CPU/GPU. Pros: no API key, no network latency, no
   per-token cost, data never leaves your machine. Cons: uses ~200MB RAM,
   first load takes ~1-2 seconds.

2. HOSTED API (e.g., OpenAI's text-embedding-3-small): Send text to an API,
   get vectors back. Pros: no local compute needed, always latest model.
   Cons: requires API key, costs money per token, adds network latency,
   your data is sent to a third party.

For this project, local inference is the right choice because:
- We're embedding research chunks repeatedly during the pipeline loop
- We don't want API costs scaling with iteration count
- The BAE Systems job description specifically lists HuggingFace (not OpenAI)
- Data privacy: research content stays on the local machine

# DECISION: We use a module-level singleton (_model) rather than passing the
# model as a parameter. This avoids loading the 90MB model multiple times
# when embed_text() is called from different nodes in the same pipeline run.
# The tradeoff is that the model stays in memory for the process lifetime,
# but 200MB is acceptable for a research pipeline.

================================================================================
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton model instance
# ---------------------------------------------------------------------------
# The model is loaded lazily on first use and cached for the process lifetime.
# This avoids the ~1-2 second load time on every call while keeping memory
# usage predictable (one model instance = ~200MB).
# ---------------------------------------------------------------------------
_model = None


def _get_model():
    """
    Lazily load and cache the sentence-transformer model.

    Returns the same model instance on every call (singleton pattern).
    The model is downloaded from HuggingFace Hub on first use (~90MB download).
    Subsequent calls return the cached instance instantly.

    To pre-download the model (useful in Docker/CI), run:
        python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
    """
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: all-MiniLM-L6-v2 (first load downloads ~90MB)")
            _model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Embedding model loaded successfully (384-dimensional output)")
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for embeddings. "
                "Install it with: pip install sentence-transformers"
            )
    return _model


def embed_text(text: str) -> list[float]:
    """
    Convert a single text string into a 384-dimensional embedding vector.

    This is the core function used throughout the RAG pipeline:
    - In research_node: embed each planner step to query PGVector for similar chunks
    - In vector_store: embed text before storing it for future retrieval
    - In chunking: embed each chunk after splitting a document

    Args:
        text: Any string (sentence, paragraph, search query, etc.)

    Returns:
        A list of 384 floats representing the text's position in semantic space.
        Texts with similar meanings will have vectors with high cosine similarity.

    Example:
        >>> vec = embed_text("What is quantum computing?")
        >>> len(vec)
        384
        >>> type(vec[0])
        float
    """
    model = _get_model()
    # .encode() returns a numpy array; .tolist() converts to plain Python list
    # for JSON serialization and PostgreSQL storage compatibility
    embedding = model.encode(text)
    return embedding.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Convert a batch of text strings into embedding vectors.

    More efficient than calling embed_text() in a loop because
    sentence-transformers internally batches the inputs and processes
    them together (better CPU/GPU utilization).

    Args:
        texts: List of strings to embed.

    Returns:
        List of 384-dimensional vectors, one per input text.
        Order is preserved: result[i] corresponds to texts[i].

    Example:
        >>> vecs = embed_texts(["quantum computing", "banana recipe"])
        >>> len(vecs)
        2
        >>> len(vecs[0])
        384
    """
    model = _get_model()
    embeddings = model.encode(texts)
    return embeddings.tolist()


def is_available() -> bool:
    """
    Check whether the embedding system can be used.

    This is the backward-compatibility guard used by research_node and other
    callers. If sentence-transformers is not installed (or fails to import
    for any reason, e.g., PyTorch compatibility issues on Python 3.14),
    this returns False and the calling code falls back to heuristic behavior.

    Returns:
        True if sentence-transformers can be imported, False otherwise.
    """
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False
