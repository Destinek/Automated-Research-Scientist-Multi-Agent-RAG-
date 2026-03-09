"""
Tests for the embeddings module (src/tools/embeddings.py).

These tests verify that the HuggingFace sentence-transformers wrapper
produces correct embeddings. No database is needed — these are pure
computation tests.

Run with: pytest tests/test_embeddings.py -v
"""

import pytest
import math


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# Skip all tests if sentence-transformers is not installed
pytest.importorskip("sentence_transformers", reason="sentence-transformers not installed")

from src.tools.embeddings import embed_text, embed_texts, is_available, _get_model


class TestEmbedText:
    """Tests for single-text embedding."""

    def test_returns_384_floats(self):
        """embed_text should return a list of exactly 384 float values."""
        vec = embed_text("What is quantum computing?")
        assert len(vec) == 384
        assert all(isinstance(x, float) for x in vec)

    def test_nonempty_input(self):
        """Even a single word should produce a valid embedding."""
        vec = embed_text("hello")
        assert len(vec) == 384
        assert any(x != 0.0 for x in vec)  # Not all zeros

    def test_deterministic(self):
        """Same input should always produce the same output."""
        vec1 = embed_text("reproducibility test")
        vec2 = embed_text("reproducibility test")
        assert vec1 == vec2


class TestEmbedTexts:
    """Tests for batch embedding."""

    def test_batch_returns_correct_count(self):
        """embed_texts should return one vector per input text."""
        texts = ["first", "second", "third"]
        vecs = embed_texts(texts)
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)

    def test_batch_matches_individual(self):
        """Batch embedding should produce the same vectors as individual calls."""
        texts = ["machine learning", "deep learning"]
        batch_vecs = embed_texts(texts)
        individual_vecs = [embed_text(t) for t in texts]
        # Allow tiny floating-point differences
        for bv, iv in zip(batch_vecs, individual_vecs):
            for b, i in zip(bv, iv):
                assert abs(b - i) < 1e-5


class TestSemanticSimilarity:
    """Tests that similar texts produce similar vectors (the whole point)."""

    def test_similar_texts_high_cosine(self):
        """Semantically similar texts should have higher cosine than unrelated texts."""
        vec_ml = embed_text("machine learning algorithms")
        vec_dl = embed_text("deep learning neural networks")
        sim = cosine_similarity(vec_ml, vec_dl)
        assert sim > 0.4, f"Expected similarity > 0.4, got {sim:.3f}"

    def test_dissimilar_texts_low_cosine(self):
        """Unrelated texts should have cosine similarity < 0.5."""
        vec_ml = embed_text("machine learning algorithms")
        vec_cook = embed_text("banana bread recipe instructions")
        sim = cosine_similarity(vec_ml, vec_cook)
        assert sim < 0.5, f"Expected similarity < 0.5, got {sim:.3f}"


class TestSingleton:
    """Tests for the lazy-loading singleton pattern."""

    def test_model_reused(self):
        """_get_model() should return the same object on repeated calls."""
        model1 = _get_model()
        model2 = _get_model()
        assert model1 is model2  # Same object in memory


class TestAvailability:
    """Tests for the is_available() guard."""

    def test_is_available_returns_true(self):
        """Should return True when sentence-transformers is installed."""
        assert is_available() is True
