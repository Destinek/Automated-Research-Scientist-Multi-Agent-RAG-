"""
================================================================================
VECTOR STORE MODULE: PGVector — PostgreSQL-based Vector Similarity Search
================================================================================

WHAT IS PGVECTOR?
-----------------
PGVector is an extension for PostgreSQL that adds a new column type called
"vector" and operators for comparing vectors by similarity. It turns your
existing PostgreSQL database into a vector database — no separate service needed.

In plain terms: you can store embeddings (lists of numbers) alongside your
regular data (text, timestamps, metadata) in the same database, and then
search for "which stored embeddings are most similar to this query embedding?"


WHY POSTGRESQL + PGVECTOR INSTEAD OF A STANDALONE VECTOR DATABASE?
------------------------------------------------------------------
Standalone vector databases (Qdrant, Pinecone, Weaviate, Milvus) are purpose-built
for vector search and offer advanced features like distributed sharding and
real-time indexing. However, for this project, PGVector is the better choice:

1. SINGLE DEPENDENCY: PostgreSQL is already the most widely-used relational
   database. Adding PGVector means one database handles both structured data
   (metadata, logs, user info) AND vector search. No separate service to
   deploy, monitor, or pay for.

2. ACID TRANSACTIONS: Your vector data participates in regular PostgreSQL
   transactions. If you insert a document and its embedding in the same
   transaction, either both succeed or both roll back — no inconsistency.

3. FAMILIAR TOOLING: SQL queries, pgAdmin, standard backup tools, standard
   hosting (AWS RDS, Azure Database, etc.) all work with PGVector. Your ops
   team already knows PostgreSQL.

4. SCALE: PGVector handles millions of vectors comfortably with IVFFlat or
   HNSW indexing. For research-scale datasets (up to ~1M vectors), it performs
   comparably to standalone vector DBs. You'd only need Qdrant/Pinecone at
   tens of millions of vectors with sub-millisecond latency requirements.

5. JOB RELEVANCE: The BAE Systems AI Engineer role specifically lists PGVector
   as a required technology.


WHAT IS COSINE SIMILARITY (AND COSINE DISTANCE)?
-------------------------------------------------
Cosine similarity measures how similar two vectors are by looking at the angle
between them, ignoring their length:

    cosine_similarity(A, B) = (A · B) / (|A| × |B|)

The result ranges from -1 to 1:
    - 1.0 = identical direction (the texts mean the same thing)
    - 0.0 = perpendicular (the texts are unrelated)
    - -1.0 = opposite direction (rare with text embeddings)

In PGVector, the `<=>` operator computes COSINE DISTANCE, which is:

    cosine_distance = 1 - cosine_similarity

So a cosine distance of 0 means identical, and 2 means opposite.
When we query, we ORDER BY distance ascending (smallest distance = most similar)
and then convert back: similarity = 1 - distance.

Example:
    "machine learning" vs "deep learning"     → similarity ≈ 0.85 (very similar)
    "machine learning" vs "banana recipe"      → similarity ≈ 0.15 (unrelated)
    "machine learning" vs "machine learning"   → similarity = 1.00 (identical)


WHY IVFFLAT INDEXING?
---------------------
Without an index, PGVector compares your query vector against EVERY row in the
table (exact nearest neighbor search). This is accurate but slow — O(n) for
n rows.

IVFFlat (Inverted File Flat) is an approximate nearest neighbor (ANN) index:
1. It partitions all vectors into "lists" (clusters) using k-means
2. At query time, it only searches the nearest clusters (not all vectors)
3. This trades a tiny accuracy loss (~1-2%) for a massive speed gain

The `lists` parameter controls how many clusters: more lists = faster queries
but more RAM. A good rule of thumb is lists = sqrt(n_rows). We default to 100,
which works well for up to ~10,000 rows. For larger datasets, increase this.

# DECISION: We use asyncpg (not psycopg2) because all nodes in this pipeline
# are async functions. Using synchronous psycopg2 would block the event loop
# during database I/O, defeating the purpose of async. asyncpg is also
# benchmarked ~3x faster than psycopg2 for typical query patterns.

# DECISION: We use a connection pool (not single connections) because the
# research_node may issue multiple queries per planner step, and the pipeline
# may loop back for multiple iterations. A pool avoids the overhead of
# establishing a new TCP connection + TLS handshake for each query.

================================================================================
"""

import os
import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Connection pool singleton
# ---------------------------------------------------------------------------
# The pool is created lazily on first use and shared across all calls.
# This is the same singleton pattern used in embeddings.py — one pool per
# process, reused across all pipeline iterations.
# ---------------------------------------------------------------------------
_pool = None


async def _get_pool():
    """
    Lazily create and return the asyncpg connection pool.

    The pool is configured from environment variables (see .env.example).
    On each new connection, we register the pgvector type so that asyncpg
    knows how to serialize/deserialize vector columns.

    Connection pool sizing:
    - min_size=2: Keep 2 connections warm (avoids cold-start latency)
    - max_size=10: Cap at 10 concurrent connections (prevents overwhelming
      a small PostgreSQL instance)
    """
    global _pool
    if _pool is None:
        try:
            import asyncpg
            from pgvector.asyncpg import register_vector
        except ImportError:
            raise ImportError(
                "asyncpg and pgvector are required for the vector store. "
                "Install them with: pip install asyncpg pgvector"
            )

        async def _init_connection(conn):
            """
            Called by asyncpg for each new connection in the pool.

            register_vector() teaches asyncpg how to handle PGVector's
            custom 'vector' column type. Without this, asyncpg would raise
            an error when reading or writing vector columns because it
            doesn't know how to serialize [0.1, 0.2, ...] into PostgreSQL's
            vector format.
            """
            await register_vector(conn)

        _pool = await asyncpg.create_pool(
            host=os.getenv("PGVECTOR_HOST", "localhost"),
            port=int(os.getenv("PGVECTOR_PORT", "5432")),
            database=os.getenv("PGVECTOR_DATABASE", "research_scientist"),
            user=os.getenv("PGVECTOR_USER", "postgres"),
            password=os.getenv("PGVECTOR_PASSWORD", ""),
            min_size=2,
            max_size=10,
            init=_init_connection,
        )
        logger.info("PGVector connection pool created successfully")
    return _pool


async def initialize_store():
    """
    Create the PGVector extension and research_chunks table if they don't exist.

    Call this once when setting up the database for the first time.
    It's safe to call multiple times (all statements use IF NOT EXISTS).

    The table schema:
    ┌──────────────────────────────────────────────────────────────────┐
    │ research_chunks                                                  │
    ├──────────────┬──────────────┬─────────────────────────────────────┤
    │ id           │ SERIAL PK    │ Auto-incrementing unique identifier │
    │ content      │ TEXT         │ The actual text chunk               │
    │ embedding    │ vector(384)  │ 384-dim vector from all-MiniLM-L6-v2│
    │ metadata     │ JSONB        │ Flexible key-value data (source,    │
    │              │              │ query, step_index, etc.)            │
    │ created_at   │ TIMESTAMPTZ  │ When this chunk was stored          │
    └──────────────┴──────────────┴─────────────────────────────────────┘

    The IVFFlat index on the embedding column enables fast approximate
    nearest neighbor search using cosine distance. See the module docstring
    for details on why IVFFlat and what the 'lists' parameter means.
    """
    pool = await _get_pool()
    async with pool.acquire() as conn:
        # Enable the pgvector extension (requires superuser on first install)
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # Create the table for storing research text chunks + their embeddings
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS research_chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector(384) NOT NULL,
                metadata JSONB DEFAULT '{}',
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)

        # Create an IVFFlat index for fast cosine similarity search.
        # vector_cosine_ops tells pgvector to use the <=> (cosine distance) operator.
        # lists=100 means 100 clusters — good for up to ~10,000 rows.
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_research_chunks_embedding
            ON research_chunks USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100);
        """)

        logger.info("PGVector store initialized: table 'research_chunks' ready")


async def store_chunk(
    content: str,
    embedding: list[float],
    metadata: Optional[dict] = None,
) -> int:
    """
    Store a single text chunk and its embedding in the vector store.

    This is called by research_node after processing each planner step,
    so that future iterations (or future pipeline runs) can retrieve
    this finding when a similar query is asked.

    Args:
        content: The text content to store (e.g., a research finding or
                 a chunk of a document).
        embedding: The 384-dimensional vector from embed_text(content).
                   Must match the vector(384) column dimension.
        metadata: Optional dict of extra info (e.g., {"query": "...",
                  "step_index": 1, "source": "web_search"}). Stored as
                  JSONB for flexible querying later.

    Returns:
        The auto-generated row ID of the inserted chunk.
    """
    pool = await _get_pool()
    async with pool.acquire() as conn:
        row_id = await conn.fetchval(
            """
            INSERT INTO research_chunks (content, embedding, metadata)
            VALUES ($1, $2, $3)
            RETURNING id;
            """,
            content,
            embedding,
            json.dumps(metadata or {}),
        )
        logger.debug(f"Stored chunk id={row_id}, content_length={len(content)}")
        return row_id


async def store_chunks(chunks: list[dict]) -> list[int]:
    """
    Batch-store multiple text chunks and their embeddings.

    More efficient than calling store_chunk() in a loop because we use
    a single database transaction for all inserts. If any insert fails,
    the entire batch is rolled back (ACID guarantee).

    Args:
        chunks: List of dicts, each with keys:
                - "content" (str): The text to store
                - "embedding" (list[float]): The 384-dim vector
                - "metadata" (dict, optional): Extra info

    Returns:
        List of auto-generated row IDs, one per inserted chunk.
    """
    pool = await _get_pool()
    ids = []
    async with pool.acquire() as conn:
        async with conn.transaction():
            for chunk in chunks:
                row_id = await conn.fetchval(
                    """
                    INSERT INTO research_chunks (content, embedding, metadata)
                    VALUES ($1, $2, $3)
                    RETURNING id;
                    """,
                    chunk["content"],
                    chunk["embedding"],
                    json.dumps(chunk.get("metadata", {})),
                )
                ids.append(row_id)
    logger.info(f"Batch-stored {len(ids)} chunks")
    return ids


async def query_similar(
    query_embedding: list[float],
    top_k: int = 5,
    threshold: float = 0.7,
) -> list[dict]:
    """
    Find the most semantically similar chunks to a query embedding.

    This is the core retrieval function in the RAG pipeline. When the
    research_node wants to find information related to a planner step,
    it embeds the step text and calls this function to retrieve the
    most relevant chunks from the vector store.

    HOW IT WORKS:
    1. PGVector computes the cosine distance between the query embedding
       and every stored embedding (or, with IVFFlat, a subset of them).
    2. Results are ordered by distance ascending (most similar first).
    3. We filter out results below the similarity threshold.
    4. We return at most top_k results.

    Args:
        query_embedding: The 384-dimensional vector to search with.
                         Typically the output of embed_text("your query").
        top_k: Maximum number of results to return (default 5).
        threshold: Minimum cosine similarity to include a result (default 0.7).
                   Range is 0.0 to 1.0. Higher = stricter matching.
                   0.7 is a reasonable default: it filters out loosely
                   related content while keeping genuinely relevant chunks.

    Returns:
        List of dicts, each with:
        - "id" (int): Row ID in the database
        - "content" (str): The stored text chunk
        - "metadata" (dict): The stored metadata
        - "similarity" (float): Cosine similarity score (0.0 to 1.0)

        Ordered by similarity descending (most similar first).
    """
    pool = await _get_pool()
    async with pool.acquire() as conn:
        # The <=> operator computes cosine DISTANCE (1 - similarity).
        # We convert to similarity for the threshold filter and return value.
        rows = await conn.fetch(
            """
            SELECT id, content, metadata,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM research_chunks
            WHERE 1 - (embedding <=> $1::vector) > $2
            ORDER BY embedding <=> $1::vector
            LIMIT $3;
            """,
            query_embedding,
            threshold,
            top_k,
        )

        results = []
        for row in rows:
            results.append({
                "id": row["id"],
                "content": row["content"],
                "metadata": json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"],
                "similarity": float(row["similarity"]),
            })

        logger.debug(
            f"query_similar: found {len(results)} chunks above threshold={threshold}"
        )
        return results


async def is_available() -> bool:
    """
    Check whether the PGVector store is reachable and usable.

    This is the backward-compatibility guard used by research_node.
    If PostgreSQL is not running, not configured, or pgvector is not
    installed, this returns False and the calling code falls back to
    heuristic behavior (the original placeholder logic).

    The check is lightweight: it acquires a connection from the pool
    and runs SELECT 1. If anything fails, it returns False.
    """
    try:
        import asyncpg  # noqa: F401
        pool = await _get_pool()
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1;")
        return True
    except Exception as e:
        logger.debug(f"PGVector not available: {e}")
        return False


async def close_pool():
    """
    Gracefully close the connection pool.

    Call this during application shutdown or at the end of tests to
    release all database connections cleanly. If not called, connections
    will be closed when the process exits, but this avoids warnings.
    """
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        logger.info("PGVector connection pool closed")
