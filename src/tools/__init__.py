"""
Tools module: Embeddings, vector store, and chunking utilities for RAG pipeline.

This module provides three core capabilities:
1. embeddings - Convert text to 384-dim vectors via HuggingFace sentence-transformers
2. vector_store - Store and query embeddings in PostgreSQL via PGVector
3. chunking - Split documents into chunks suitable for embedding and retrieval

Usage:
    from src.tools.embeddings import embed_text, embed_texts
    from src.tools.chunking import chunk_text, chunk_texts, chunk_and_embed
    from src.tools.vector_store import store_chunk, query_similar  # async functions
"""

from src.tools.embeddings import embed_text, embed_texts
from src.tools.chunking import chunk_text, chunk_texts, chunk_and_embed

__all__ = [
    "embed_text",
    "embed_texts",
    "chunk_text",
    "chunk_texts",
    "chunk_and_embed",
]
# Note: vector_store functions are async and should be imported directly:
#   from src.tools.vector_store import store_chunk, query_similar, initialize_store
