# Quick Reference: ResearchState + Planner Node

## The Foundation: ResearchState (TypedDict)

```
┌─────────────────────────────────────────────────────────────┐
│                    ResearchState                             │
│  (Central data structure for all agents to share)            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  CORE RESEARCH DATA:                                        │
│  ├─ query: str                    [User's question]         │
│  ├─ research_context: str         [Background constraints]  │
│  │                                                           │
│  PLANNING PHASE:                                            │
│  ├─ planner_steps: List[str] ⊕    [Search tasks] (+append) │
│  ├─ plan_approved: bool           [Router gate]             │
│  │                                                           │
│  RESEARCH & ITERATION:                                      │
│  ├─ research_results: List[str] ⊕ [Found papers] (+append) │
│  ├─ synthesis: str                [Combined findings]       │
│  ├─ quality_score: float          [0.0-1.0 confidence]     │
│  ├─ iteration_count: int          [Loop counter]            │
│  │                                                           │
│  PRODUCTION SAFETY:                                         │
│  ├─ hallucination_flags: List[str] ⊕  [Suspicious claims]  │
│  ├─ processing_log: List[dict] ⊕      [Audit trail]        │
│  ├─ error_message: str                [If something broke]  │
│  │                                                           │
│  FINAL OUTPUT:                                              │
│  └─ final_report: str             [Delivered to user]      │
│                                                              │
│  ⊕ = Annotated with operator.add (append-only)             │
└─────────────────────────────────────────────────────────────┘
```

## State Flow Through Planner Node

```
INPUT STATE                    PLANNER NODE                 OUTPUT STATE
┌──────────────────┐         ┌──────────────────┐         ┌──────────────────┐
│ query: "How does │         │ 1. Validate      │         │ query: "How does │
│ RAG work?"       │         │    query length  │         │ RAG work?"       │
│                  │  ──→    │                  │    ──→   │                  │
│ planner_steps: []│         │ 2. Generate      │         │ planner_steps: ⊕ │
│                  │         │    research plan │         │    ["Search...",  │
│ hallucination... │         │                  │         │     "Find impl",  │
│    flags: []     │         │ 3. Validate plan │         │     "Check for.."]
│                  │         │    (no duplicates)         │                  │
│ processing_log:[]│         │                  │         │ plan_approved:✓  │
│                  │         │ 4. Log to        │         │                  │
└──────────────────┘         │    processing_log│         │ processing_log: ⊕│
                             └──────────────────┘         │  [{timestamp,    │
                                                          │    node: planner,│
                                                          │    status: ok}]  │
                                                          └──────────────────┘
                                                          
                                                          LangGraph MERGES:
                                                          • Appends: planner_steps
                                                          • Overwrites: plan_approved
                                                          • Appends: processing_log
```

## Code Anatomy: What Each Part Does

### 1. The Signature (Contract)
```python
async def planner_node(state: ResearchState) -> dict[str, Any]:
    ↑                      ↑           ↑           ↑          ↑
    │                      │           │           │          └─ Return format
    │                      │           │           └────────────  Input parameter
    │                      │           └───────────────────────── Type hint (safe)
    │                      └──────────────────────────────────── Async (non-blocking I/O)
    └─────────────────────────────────────────────────────────── Entry point
```

### 2. The Error Handling
```python
try:
    planner_steps = _generate_research_plan(query, context)
except Exception as e:
    return {
        "error_message": str(e),                # Document failure
        "plan_approved": False,                 # GATE: Don't proceed
        "processing_log": [{"error": str(e)}]   # AUDIT: Log what happened
    }
```

### 3. The Hallucination Check
```python
hallucination_flags = _validate_plan(planner_steps, query)
# Empty list = safe
# Non-empty = suspicious patterns detected (duplicates, vague steps, etc.)

plan_approved = (len(hallucination_flags) == 0  # No suspicions
                 and len(planner_steps) > 0)     # Has actual steps
```

### 4. The Return (Partial State Update)
```python
return {
    "planner_steps": planner_steps,           # ← Will be APPENDED
    "plan_approved": plan_approved,           # ← Will OVERWRITE
    "hallucination_flags": hallucination_flags,  # ← Will be APPENDED
    "processing_log": [log_entry]             # ← Will be APPENDED
    
    # Note: We DON'T return query (doesn't change)
    # Note: We DON'T return research_results (not computed here)
}
```

## Helper Functions: The Builders

### `_generate_research_plan(query, context) -> List[str]`
```
Input:  "How does RAG handle hallucination?" + "Focus on 2024 papers"
        ↓
Process: Extract keywords, create search strategies
        ↓
Output: ["Search RAG papers", "Find hallucination solutions", ...]
```

**Production swap**: Replace keyword extraction with LLM call:
```python
response = await llm.agenerate(
    prompt=f"Break this into 3-5 search tasks: {query}"
)
return response.split("\n")
```

### `_validate_plan(steps, query) -> List[str]`
```
Input:  ["Search RAG", "Search RAG", "Find impl"]  # Has duplicate!
        ↓
Check 1: Any duplicates? YES → flag it
Check 2: All steps have min length? YES
Check 3: Empty plan? NO
        ↓
Output: ["Plan has 1 duplicate steps"]  # Non-empty = suspicious
```

---

## How to Use This in LangGraph

```python
from langgraph.graph import StateGraph

# Create the graph
graph_builder = StateGraph(ResearchState)

# Add the planner node
graph_builder.add_node("planner", planner_node)

# Add routing logic
def router(state: ResearchState) -> str:
    if state.get("plan_approved"):
        return "research_node"  # Proceed
    elif state.get("iteration_count", 0) < 3:
        return "planner"  # Retry planner
    else:
        return "error_handler"  # Give up

# Add edges
graph_builder.add_conditional_edges("planner", router)

# Compile
graph = graph_builder.compile()

# Run it!
result = await graph.ainvoke({
    "query": "How does RAG work?",
    "research_context": "Recent papers only",
    "planner_steps": [],
    "plan_approved": False,
    # ... other fields
})
```

---

## Checklist: Before You Ship This

- [ ] Type hints on all functions
- [ ] Docstrings explain the "why" (not just the "what")
- [ ] Error handling returns graceful failure (error_message field)
- [ ] Hallucination detection catches common LLM mistakes
- [ ] Logging to processing_log for production debugging
- [ ] Async/await (non-blocking I/O)
- [ ] Only returns fields it modified (let LangGraph merge)
- [ ] iteration_count increments to prevent infinite loops
- [ ] Tests verify state merging works correctly

---

## What's Next?

1. **research_node**: Takes planner_steps and executes them (calls search APIs)
2. **analyzer_node**: Scores quality, decides if more research needed
3. **report_writer_node**: Synthesizes findings into final report
4. **error_handler_node**: Gracefully handles failures from any node
5. **LangGraph compilation**: Wire everything together with routing logic
