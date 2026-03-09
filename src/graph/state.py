"""
Research State: Central data structure for multi-agent research flow.

This uses TypedDict for runtime type hints (unlike Pydantic, no validation overhead).
The 'Annotated' pattern with operator.add enables **reducer semantics**: 
each node appends to lists rather than replacing them. This is critical for:
  - Audit trails (seeing all intermediate results)
  - Debugging multi-step agent failures
  - Production visibility

Think of this like a ledger in distributed systems: append-only, immutable, traceable.
"""

from typing import TypedDict, List, Annotated, Literal
import operator
from datetime import datetime


class ResearchState(TypedDict, total=False):
    """
    Central state object passed between all agent nodes.
    
    Fields marked 'total=False' mean all keys are optional (important for incremental updates).
    
    Production Pattern: Using TypedDict instead of Pydantic here because:
    - No validation overhead per state update (performance critical in agents)
    - Simpler JSON serialization for logging/debugging
    - Static type checking still works with mypy
    """
    
    # Core Research Context
    query: str
    """The initial research question/topic"""
    
    research_context: str
    """Background/constraints on what we're researching (e.g., 'Focus on 2024 papers')"""
    
    # Planning Phase
    planner_steps: Annotated[List[str], operator.add]
    """Appends all planning steps (e.g., ['search for RAG papers', 'filter by relevance'])"""
    
    plan_approved: bool
    """Router logic: Should we execute this plan or re-plan?"""
    
    # Research & Execution Phase
    research_results: Annotated[List[str], operator.add]
    """Appends all discovered sources/findings (immutable append prevents data loss)"""
    
    synthesis: str
    """Intermediate synthesis of results (can be overwritten as we refine)"""
    
    # Quality Control & Iteration
    quality_score: float
    """0.0-1.0: Does current synthesis meet accuracy requirements?"""
    
    iteration_count: int
    """Prevents infinite loops in agent execution (max_iterations check)"""
    
    hallucination_flags: Annotated[List[str], operator.add]
    """Production safety: Log any suspicious claims the LLM made"""
    
    # Final Output
    final_report: str
    """The synthesized research report delivered to user"""
    
    # RAG Retrieval Audit Trail
    retrieved_chunks: Annotated[List[dict], operator.add]
    """Chunks retrieved from PGVector during research, for observability.
    Each entry: {'step': str, 'chunk_id': int, 'similarity': float, 'content_preview': str}
    Append-only so the full retrieval history is preserved across loop-back iterations."""

    # Observability & Debugging
    processing_log: Annotated[List[dict], operator.add]
    """Each node appends structured logs: {'timestamp', 'node', 'action', 'status'}"""

    error_message: str
    """If a node fails, document the error for graceful handling"""