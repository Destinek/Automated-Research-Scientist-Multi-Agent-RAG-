# Automated Research Scientist - Architecture Guide

## Part 1: State Flow & LangGraph Mechanics

### The Core Insight: State as Shared Memory

In a multi-agent system, **state** is the single source of truth. Think of it like a Java class shared across all threads:

```
ResearchState (TypedDict)
├── query: str                    [IMMUTABLE: set once by user]
├── planner_steps: List[str]      [APPEND-ONLY: planner adds, researcher reads]
├── research_results: List[str]   [APPEND-ONLY: each search appends findings]
├── quality_score: float          [MUTABLE: analyzer updates per iteration]
└── processing_log: List[dict]    [APPEND-ONLY: every node logs actions]
```

### Why TypedDict + Annotated with `operator.add`?

```python
research_results: Annotated[List[str], operator.add]
```

This tells LangGraph: **"Don't replace this field, append to it"**

**Without it (wrong):**
```python
# Node 1 returns: research_results = ["Paper A", "Paper B"]
# Node 2 returns: research_results = ["Paper C"]
# Result: ["Paper C"]  ❌ Lost Papers A and B!
```

**With it (correct):**
```python
# Node 1 returns: research_results = ["Paper A", "Paper B"]
# Node 2 returns: research_results = ["Paper C"]
# Result: ["Paper A", "Paper B", "Paper C"]  ✅ Audit trail preserved!
```

This is like an append-only log in distributed systems—critical for production visibility.

---

## Part 2: How Nodes Transform State

### Node Execution Flow

```
ResearchState (current)
    ↓
  [Node] async function
    ├─ Read query, planner_steps, etc.
    ├─ Process (call LLM, search DB, etc.)
    ├─ Return dict[str, Any] with ONLY modified fields
    ↓
LangGraph Merger
    ├─ For append-only fields: state.field + node_return
    ├─ For regular fields: node_return overwrites
    ↓
ResearchState (updated)
```

### Example: Planner Node in Detail

```python
async def planner_node(state: ResearchState) -> dict[str, Any]:
    # 1. READ from state (doesn't modify it)
    query = state.get("query", "")
    
    # 2. PROCESS
    planner_steps = _generate_research_plan(query)
    hallucination_flags = _validate_plan(planner_steps, query)
    
    # 3. RETURN only what we modified
    return {
        "planner_steps": planner_steps,      # ← Will be APPENDED (not replaced)
        "plan_approved": True,                # ← Will be OVERWRITTEN
        "hallucination_flags": hallucination_flags,  # ← Will be APPENDED
        "processing_log": [log_entry]        # ← Will be APPENDED
    }
```

**What happens in LangGraph:**
```
Input state:
{
  query: "How does RAG handle hallucination?",
  planner_steps: [],  # Empty
  plan_approved: False,
  hallucination_flags: [],
  processing_log: []
}

After planner_node returns:
{
  query: "How does RAG handle hallucination?",  # Unchanged
  planner_steps: ["Search RAG papers", "Find hallucination solutions", ...],  # APPENDED
  plan_approved: True,  # OVERWRITTEN
  hallucination_flags: [],  # APPENDED (empty list, so no change)
  processing_log: [{timestamp, node: "planner", ...}]  # APPENDED
}
```

---

## Part 3: Error Handling & Production Patterns

### Pattern 1: Graceful Degradation

```python
try:
    planner_steps = _generate_research_plan(query)
except Exception as e:
    logger.error(f"Planner failed: {e}")
    # Don't crash the whole system!
    return {
        "error_message": str(e),
        "plan_approved": False,  # Route to error handler
        "processing_log": [{"status": "error", "error": str(e)}]
    }
```

### Pattern 2: Hallucination Detection

Before trusting LLM output, validate it:

```python
def _validate_plan(steps: list[str], original_query: str) -> list[str]:
    flags = []
    
    # Check for duplicates (LLM sometimes repeats itself)
    if len(set(s.lower() for s in steps)) < len(steps):
        flags.append("Duplicate steps detected")
    
    # Check for completely empty output
    if not steps:
        flags.append("No steps generated")
    
    return flags  # Empty = safe, non-empty = suspicious
```

### Pattern 3: Observability via Logging

```python
log_entry = {
    "timestamp": datetime.now().isoformat(),
    "node": "planner_node",
    "action": "generated_plan",
    "status": "success",
    "execution_ms": elapsed_time,
    "plan_steps_count": len(planner_steps)
}
# Append to processing_log for audit trail
```

---

## Part 4: Routing Between Nodes

After the planner completes, LangGraph needs to know: **What's next?**

```python
def should_continue_planning(state: ResearchState) -> str:
    """Conditional routing: Replan or proceed to research?"""
    
    if not state.get("plan_approved"):
        return "planner_node"  # Loop: plan again if first attempt failed
    
    if state.get("hallucination_flags"):
        return "planner_node"  # Loop: suspicious plan, try again
    
    return "research_node"  # Proceed to next phase
```

This is where you define the **multi-agent workflow**. Similar to Java's Strategy pattern.

---

## Part 5: Java Engineer → Python/LangGraph Translation

| Java Concept | LangGraph Equivalent | Purpose |
|---|---|---|
| Shared class fields | `ResearchState` (TypedDict) | Central state |
| Method that modifies fields | `async def node()` | Transforms state |
| Interface contract | Type hints (`dict[str, Any]`) | Ensure compatibility |
| Thread-safe queue | LangGraph's state merger | Safe updates |
| Logging/audit | `processing_log` (append-only) | Production visibility |
| Try-catch | Return `error_message` field | Graceful errors |
| Switch/case routing | Conditional function returns | Next node selection |

---

## Production Checklist for Each Node

Before shipping a node, verify:

- [ ] **Type hints**: All function args and returns typed
- [ ] **Error handling**: Try-catch with logging
- [ ] **Hallucination checks**: Validate LLM output before using
- [ ] **Observability**: Log every action with timestamps
- [ ] **Rate limiting**: Use async/await (don't block)
- [ ] **Idempotency**: Same input → same output (testable)
- [ ] **Documentation**: Docstring explains the "why", not just the "what"

---

## Next Steps

1. **Test the state**: Run `tests/test_state_flow.py` to verify state merging
2. **Add research_node**: Node that executes planner_steps and populates research_results
3. **Add analyzer_node**: Scores quality and decides if more research needed
4. **Connect with LangGraph**: Build the actual graph with edges and routing

