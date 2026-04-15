can # Automated Research Scientist

A multi-agent research pipeline built with **LangGraph** that automates complex research queries using a RAG (Retrieval-Augmented Generation) architecture.

## Architecture

```
START → [Planner] → [Research] → [Analyzer] → [Router] → [Writer] → END
                        ↑                         │
                        └─── loop back (max 3x) ───┘
```

**Nodes:**
- **Planner** — breaks a research query into actionable search steps
- **Research** — executes steps, retrieves relevant chunks from PGVector via semantic search
- **Analyzer** — synthesizes findings using grounded answering (LLM-based) or heuristic fallback
- **Writer** — generates the final research report

## RAG Pipeline Features

### 1. PGVector — PostgreSQL Vector Store

**What:** Stores text chunks and their embeddings in PostgreSQL using the [pgvector](https://github.com/pgvector/pgvector) extension. Supports cosine similarity search for semantic retrieval.

**Where:** `src/tools/vector_store.py`

**Setup:**
```bash
# Install PostgreSQL and pgvector extension
# Create a database
createdb research_scientist

# Set connection details in .env (copy from .env.example)
cp .env.example .env
# Edit .env with your PostgreSQL credentials

# Initialize the table and index (from Python)
python -c "
import asyncio
from src.tools.vector_store import initialize_store
asyncio.run(initialize_store())
"
```

**Test:** `pytest tests/test_vector_store.py -v` (requires running PostgreSQL)

---

### 2. HuggingFace Embeddings — Local Sentence Transformers

**What:** Converts text into 384-dimensional vectors using the `all-MiniLM-L6-v2` model from HuggingFace. Runs locally — no API key or network calls needed.

**Where:** `src/tools/embeddings.py`

**Setup:**
```bash
pip install sentence-transformers

# Pre-download the model (~90MB, happens automatically on first use)
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

**Usage:**
```python
from src.tools.embeddings import embed_text, embed_texts

vec = embed_text("What is quantum computing?")  # Returns list of 384 floats
vecs = embed_texts(["text A", "text B"])         # Batch embedding
```

**Test:** `pytest tests/test_embeddings.py -v` (no database needed)

---

### 3. Chunking & Retrieval with Grounded Answering

**What:** Splits documents into semantically coherent chunks using `RecursiveCharacterTextSplitter`, then retrieves relevant chunks during research and synthesizes findings using grounded answering (LLM is constrained to only use retrieved evidence).

**Where:**
- Chunking: `src/tools/chunking.py`
- Grounded answering: `_grounded_synthesize()` in `src/agents/nodes.py`

**Setup:**
```bash
pip install langchain-text-splitters langchain-openai

# For grounded answering, add your OpenAI API key to .env
echo "OPENAI_API_KEY=sk-your-key-here" >> .env
```

**Usage:**
```python
from src.tools.chunking import chunk_text, chunk_and_embed

chunks = chunk_text("A very long document...", chunk_size=500, chunk_overlap=50)
ready_for_db = chunk_and_embed("A very long document...")  # Chunks + embeddings
```

**Test:** `pytest tests/test_chunking.py -v` (no database needed)

---

## Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run without infrastructure (heuristic fallback)
```python
import asyncio
from src.graph import build_research_graph

async def main():
    graph = build_research_graph()
    result = await graph.ainvoke({
        "query": "What are the latest advances in quantum computing?",
        "planner_steps": [],
        "research_results": [],
        "processing_log": [],
        "hallucination_flags": [],
        "retrieved_chunks": [],
    })
    print(result["final_report"])

asyncio.run(main())
```

If PGVector and sentence-transformers are not available, the pipeline automatically falls back to heuristic behavior — no configuration needed.

### Run with full RAG pipeline
1. Set up PostgreSQL with pgvector
2. Copy `.env.example` to `.env` and fill in credentials
3. Initialize the vector store: `python -c "import asyncio; from src.tools.vector_store import initialize_store; asyncio.run(initialize_store())"`
4. Add your OpenAI API key to `.env` for grounded answering
5. Run the pipeline as above — it will automatically use RAG when tools are available

## Running Tests

```bash
# All tests (vector store tests skipped if no DB)
pytest tests/ -v

# Just embeddings (no DB needed)
pytest tests/test_embeddings.py -v

# Just chunking (no DB needed)
pytest tests/test_chunking.py -v

# Vector store (requires PostgreSQL)
pytest tests/test_vector_store.py -v

# Existing pipeline tests (always work, use fallback path)
pytest tests/test_full_pipeline.py tests/test_graph_builder.py -v
```

## Project Structure

```
src/
├── agents/
│   ├── nodes.py          # 4 async agent nodes (planner, research, analyzer, writer)
│   └── __init__.py
├── graph/
│   ├── state.py          # ResearchState TypedDict with reducer semantics
│   ├── builder.py        # LangGraph StateGraph construction and routing
│   └── __init__.py
└── tools/
    ├── embeddings.py     # HuggingFace sentence-transformers wrapper
    ├── vector_store.py   # PGVector async CRUD operations
    ├── chunking.py       # RecursiveCharacterTextSplitter utilities
    └── __init__.py
```
