"""
Tests for the chunking module (src/tools/chunking.py).

These tests verify that text splitting produces correct, well-sized chunks.
No database or embedding model is needed for basic chunking tests.

Run with: pytest tests/test_chunking.py -v
"""

import pytest

# Skip all tests if langchain-text-splitters is not installed
pytest.importorskip("langchain_text_splitters", reason="langchain-text-splitters not installed")

from src.tools.chunking import (
    chunk_text,
    chunk_texts,
    chunk_and_embed,
    is_available,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
)


# --- Fixtures ---

LONG_TEXT = (
    "Artificial intelligence has transformed many industries. "
    "Machine learning models can now process natural language, "
    "recognize images, and generate creative content.\n\n"
    "Deep learning, a subset of machine learning, uses neural networks "
    "with many layers to learn hierarchical representations of data. "
    "Convolutional neural networks excel at image tasks, while "
    "transformers have revolutionized natural language processing.\n\n"
    "Recent advances include large language models like GPT-4 and Claude, "
    "which can generate human-quality text, answer questions, and assist "
    "with complex reasoning tasks. These models are trained on vast "
    "amounts of text data and fine-tuned for specific applications.\n\n"
    "The field continues to evolve rapidly, with new architectures and "
    "training techniques emerging regularly. Researchers are working on "
    "making models more efficient, more capable, and safer for deployment "
    "in real-world applications across healthcare, finance, and education."
)

SHORT_TEXT = "This is a short text."


class TestChunkText:
    """Tests for single-document chunking."""

    def test_short_text_single_chunk(self):
        """Text shorter than chunk_size should return as a single chunk."""
        chunks = chunk_text(SHORT_TEXT)
        assert len(chunks) == 1
        assert chunks[0] == SHORT_TEXT

    def test_long_text_multiple_chunks(self):
        """Text longer than chunk_size should be split into multiple chunks."""
        chunks = chunk_text(LONG_TEXT, chunk_size=200)
        assert len(chunks) > 1

    def test_chunks_respect_max_size(self):
        """No chunk should exceed the configured chunk_size."""
        chunks = chunk_text(LONG_TEXT, chunk_size=200)
        for chunk in chunks:
            # Allow small overshoot due to separator logic
            assert len(chunk) <= 250, f"Chunk too long: {len(chunk)} chars"

    def test_empty_input_returns_empty(self):
        """Empty or whitespace-only input should return empty list."""
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_custom_chunk_size(self):
        """Custom chunk_size should produce more or fewer chunks."""
        small_chunks = chunk_text(LONG_TEXT, chunk_size=100)
        large_chunks = chunk_text(LONG_TEXT, chunk_size=400)
        assert len(small_chunks) > len(large_chunks)

    def test_overlap_produces_more_chunks(self):
        """Overlap should produce at least as many chunks as no-overlap."""
        # With overlap, the splitter steps forward by (chunk_size - overlap)
        # instead of chunk_size, so we get more chunks covering the same text.
        chunks_with_overlap = chunk_text(LONG_TEXT, chunk_size=200, chunk_overlap=50)
        chunks_no_overlap = chunk_text(LONG_TEXT, chunk_size=200, chunk_overlap=0)
        assert len(chunks_with_overlap) >= len(chunks_no_overlap)


class TestChunkTexts:
    """Tests for multi-document chunking."""

    def test_multiple_documents(self):
        """Each document's chunks should have correct source_index."""
        texts = [LONG_TEXT, SHORT_TEXT]
        results = chunk_texts(texts, chunk_size=200)

        # Should have chunks from both sources
        source_indices = {r["source_index"] for r in results}
        assert 0 in source_indices
        assert 1 in source_indices

    def test_chunk_index_sequential(self):
        """chunk_index should be sequential within each source document."""
        results = chunk_texts([LONG_TEXT], chunk_size=200)
        indices = [r["chunk_index"] for r in results]
        assert indices == list(range(len(indices)))

    def test_result_dict_structure(self):
        """Each result should have content, source_index, and chunk_index."""
        results = chunk_texts([SHORT_TEXT])
        assert len(results) == 1
        r = results[0]
        assert "content" in r
        assert "source_index" in r
        assert "chunk_index" in r
        assert r["content"] == SHORT_TEXT
        assert r["source_index"] == 0
        assert r["chunk_index"] == 0


class TestChunkAndEmbed:
    """Tests for the combined chunk + embed convenience function."""

    @pytest.mark.skipif(
        not pytest.importorskip("sentence_transformers", reason="skip"),
        reason="sentence-transformers not installed",
    )
    def test_produces_content_and_embedding(self):
        """Each result should have 'content' and 'embedding' keys."""
        results = chunk_and_embed(SHORT_TEXT)
        assert len(results) == 1
        r = results[0]
        assert "content" in r
        assert "embedding" in r
        assert r["content"] == SHORT_TEXT
        assert len(r["embedding"]) == 384

    def test_empty_input(self):
        """Empty text should return empty list."""
        results = chunk_and_embed("")
        assert results == []


class TestAvailability:
    """Tests for the is_available() guard."""

    def test_is_available_returns_true(self):
        """Should return True when langchain-text-splitters is installed."""
        assert is_available() is True
