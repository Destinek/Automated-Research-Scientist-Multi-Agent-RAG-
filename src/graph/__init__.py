"""Graph module: State definitions and graph orchestration."""

from src.graph.state import ResearchState


def build_research_graph():
    """Lazy import to avoid circular dependency (builder → nodes → state → __init__ → builder)."""
    from src.graph.builder import build_research_graph as _build
    return _build()


def should_continue(state):
    """Lazy import to avoid circular dependency."""
    from src.graph.builder import should_continue as _should_continue
    return _should_continue(state)


__all__ = ["ResearchState", "build_research_graph", "should_continue"]

