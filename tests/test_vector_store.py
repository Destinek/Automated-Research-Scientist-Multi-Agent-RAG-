"""
Tests for the vector store module (src/tools/vector_store.py).

These tests require a running PostgreSQL instance with the pgvector extension.
They are automatically SKIPPED if the database is not available.

Setup:
    1. Install PostgreSQL and the pgvector extension
    2. Create a database: createdb research_scientist
    3. Set environment variables (or use defaults in .env.example)
    4. Run: pytest tests/test_vector_store.py -v

If PostgreSQL is not available, these tests are skipped gracefully.
"""

import pytest
import asyncio

# ---------------------------------------------------------------------------
# Skip logic: check if PGVector is reachable before running any tests
# ---------------------------------------------------------------------------


def _check_db_available() -> bool:
    """Synchronous wrapper to check DB availability for pytest marker."""
    try:
        import asyncpg  # noqa: F401
        from src.tools.vector_store import is_available
        return asyncio.get_event_loop().run_until_complete(is_available())
    except Exception:
        return False


# Skip the entire module if the database is not reachable
pytestmark = pytest.mark.skipif(
    not _check_db_available(),
    reason="PostgreSQL with pgvector not available — skipping vector store tests",
)


from src.tools.vector_store import (
    initialize_store,
    store_chunk,
    store_chunks,
    query_similar,
    close_pool,
)
from src.tools.embeddings import embed_text


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def event_loop_cleanup():
    """Ensure the connection pool is cleaned up after each test."""
    yield
    asyncio.get_event_loop().run_until_complete(close_pool())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInitializeStore:
    """Tests for database schema initialization."""

    def test_initialize_creates_table(self):
        """initialize_store() should create the research_chunks table."""
        asyncio.get_event_loop().run_until_complete(initialize_store())
        # If no exception is raised, the table was created or already exists


class TestStoreAndQuery:
    """Tests for storing and retrieving chunks."""

    def test_store_single_chunk(self):
        """store_chunk should insert a row and return its ID."""
        async def _test():
            await initialize_store()
            embedding = embed_text("test chunk about machine learning")
            row_id = await store_chunk(
                content="Machine learning is a subset of artificial intelligence.",
                embedding=embedding,
                metadata={"source": "test"},
            )
            assert isinstance(row_id, int)
            assert row_id > 0

        asyncio.get_event_loop().run_until_complete(_test())

    def test_query_returns_similar(self):
        """query_similar should return chunks that are semantically related."""
        async def _test():
            await initialize_store()

            # Store a chunk about ML
            ml_embedding = embed_text("machine learning algorithms and models")
            await store_chunk(
                content="Machine learning uses algorithms to learn patterns from data.",
                embedding=ml_embedding,
                metadata={"topic": "ml"},
            )

            # Query with a similar topic
            query_emb = embed_text("how do ML models learn from data?")
            results = await query_similar(
                query_embedding=query_emb,
                top_k=5,
                threshold=0.3,
            )

            assert len(results) > 0
            assert results[0]["similarity"] > 0.3
            assert "content" in results[0]
            assert "metadata" in results[0]

        asyncio.get_event_loop().run_until_complete(_test())

    def test_query_respects_top_k(self):
        """query_similar should return at most top_k results."""
        async def _test():
            await initialize_store()

            # Store multiple chunks
            for i in range(10):
                emb = embed_text(f"research finding number {i} about AI")
                await store_chunk(
                    content=f"Finding {i}: AI research continues to advance.",
                    embedding=emb,
                )

            query_emb = embed_text("AI research findings")
            results = await query_similar(
                query_embedding=query_emb,
                top_k=3,
                threshold=0.1,
            )

            assert len(results) <= 3

        asyncio.get_event_loop().run_until_complete(_test())

    def test_query_respects_threshold(self):
        """Results below the similarity threshold should be excluded."""
        async def _test():
            await initialize_store()

            # Store something about cooking (unrelated to ML)
            emb = embed_text("banana bread recipe with walnuts")
            await store_chunk(
                content="Mix flour, sugar, bananas, and walnuts. Bake at 350F.",
                embedding=emb,
            )

            # Query about ML — cooking chunk should be below high threshold
            query_emb = embed_text("machine learning optimization algorithms")
            results = await query_similar(
                query_embedding=query_emb,
                top_k=5,
                threshold=0.9,
            )

            # With threshold=0.9, unrelated content should be filtered out
            for r in results:
                assert r["similarity"] > 0.9

        asyncio.get_event_loop().run_until_complete(_test())


class TestStoreChunksBatch:
    """Tests for batch insertion."""

    def test_batch_store(self):
        """store_chunks should insert multiple rows in one transaction."""
        async def _test():
            await initialize_store()

            chunks = []
            for i in range(5):
                chunks.append({
                    "content": f"Batch chunk {i} about neural networks.",
                    "embedding": embed_text(f"neural network architecture {i}"),
                    "metadata": {"batch_index": i},
                })

            ids = await store_chunks(chunks)
            assert len(ids) == 5
            assert all(isinstance(id_, int) for id_ in ids)

        asyncio.get_event_loop().run_until_complete(_test())
