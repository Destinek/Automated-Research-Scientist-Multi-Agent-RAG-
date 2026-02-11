"""
Agent Nodes: Individual functions that transform state.

Architecture Pattern: ReAct (Reasoning + Acting)
────────────────────────────────────────────────
Each node:
1. Receives the current state (read-only)
2. Reasons about what needs to happen
3. Takes an action (calls LLM, searches, analyzes)
4. Returns only the fields it updated
5. LangGraph merges return into full state using reducer semantics

This design is similar to event sourcing: each node is an atomic event that
transforms the state. Nodes are pure functions given the same state input.
"""

from datetime import datetime
from src.graph.state import ResearchState
from typing import Any, Optional
import logging

# Setup logging for production observability
logger = logging.getLogger(__name__)


async def planner_node(state: ResearchState) -> dict[str, Any]:
    """
    Planner Node: Breaks down research query into actionable search strategy.
    
    Pattern: Think → Plan → Validate → Return
    
    **Why this node matters in a multi-agent system:**
    ───────────────────────────────────────────────
    In naive RAG, you'd just search immediately. But for complex research queries,
    you need REASONING first:
    - Query: "How do RAG systems handle hallucination?"
    - Bad: Search for "hallucination" (too broad, 1M results)
    - Good: Search for ["RAG hallucination mitigation", "fact-checking in RAG", "retrieval reranking"]
    
    This node IS that reasoning phase. It's the "T" in ReAct.
    
    **Args:**
        state: ResearchState with 'query' populated, planning fields empty
        
    **Returns:**
        dict containing:
        - planner_steps: List of search queries/research steps
        - processing_log: Structured log entry for observability
        - plan_approved: Boolean routing signal (could be False if query is unclear)
        
    **Production Concerns Handled:**
    
    1. Error Handling:
       - What if the LLM times out? Catch, log, return error_message
       - Fall back to keyword-based planning if LLM fails
       
    2. Hallucination Mitigation:
       - Validate that planner_steps are reasonable (not empty, not duplicates)
       - Log suspicious patterns
       
    3. Rate Limiting:
       - Async/await allows the graph to handle multiple agents concurrently
       - Future: Add retry logic with exponential backoff
       
    4. Observability:
       - Every action gets logged with timestamp
       - processing_log is append-only, so we never lose history
    """
    
    start_time = datetime.now()
    node_name = "planner_node"
    
    try:
        query = state.get("query", "")
        research_context = state.get("research_context", "")
        
        # Validation: Ensure we have a query to plan for
        if not query or len(query.strip()) < 10:  # Require minimum meaningful length
            error_msg = f"Invalid query: '{query}' (too short or empty, min 10 chars)"
            logger.warning(error_msg)
            return {
                "error_message": error_msg,
                "plan_approved": False,
                "processing_log": [{
                    "timestamp": start_time.isoformat(),
                    "node": node_name,
                    "action": "validation_failed",
                    "status": "error",
                    "details": error_msg
                }]
            }
        
        # ===== PLANNING LOGIC =====
        # In production, this would call Claude/GPT with a prompt like:
        # "Given this research query, break it into 3-5 specific search tasks"
        
        # For now, we'll use a simple heuristic planner (replace with LLM later)
        planner_steps = _generate_research_plan(query, research_context)
        
        # ===== HALLUCINATION CHECK =====
        # Validate the plan makes sense
        hallucination_flags = _validate_plan(planner_steps, query)
        
        # ===== ROUTE DECISION =====
        # Only approve the plan if it passed validation
        plan_approved = len(hallucination_flags) == 0 and len(planner_steps) > 0
        
        # ===== LOG & RETURN =====
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "node": node_name,
            "action": "generated_plan",
            "status": "success",
            "plan_steps_count": len(planner_steps),
            "plan_approved": plan_approved,
            "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
        }
        logger.info(f"Planner generated {len(planner_steps)} steps for query: {query}")
        
        return {
            "planner_steps": planner_steps,
            "plan_approved": plan_approved,
            "hallucination_flags": hallucination_flags,
            "processing_log": [log_entry],
            "error_message": ""  # Success: no error
        }
        
    except Exception as e:
        # Production: Catch unexpected errors and surface them gracefully
        error_msg = f"Planner node failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        
        return {
            "error_message": error_msg,
            "plan_approved": False,
            "processing_log": [{
                "timestamp": datetime.now().isoformat(),
                "node": node_name,
                "action": "exception",
                "status": "error",
                "error": str(e),
                "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
            }]
        }

async def research_node(state: ResearchState) -> dict[str, Any]:
    """
    Execute each planner_step and collect findings.
    
    Pattern: Execute → Validate → Synthesize
    
    **Why this node matters:**
    ──────────────────────────
    Planner told us WHAT to search. Now we actually DO the searching.
    This is the "A" in ReAct (Acting phase).
    
    For each planner_step:
    1. Execute it (call search API, scrape, etc.)
    2. Collect results
    3. Log what we found
    4. Decide if we need more research or have enough
    
    **Args:**
        state: ResearchState with planner_steps populated
        
    **Returns:**
        dict containing:
        - research_results: List of findings (will be appended)
        - iteration_count: Incremented
        - processing_log: Log entry for each step
        - error_message: If a search failed
        
    **Production Concerns Handled:**
    
    1. Parallel vs Sequential:
       - Current: Sequential (easier to debug, safer)
       - Future: Parallel with asyncio.gather() for speed
       
    2. Partial Failures:
       - If step 3 fails, continue with remaining steps
       - Don't lose steps 1-2's results
       - Log which step failed for debugging
       
    3. Quality Gate:
       - Check if results are relevant to original query
       - Set iteration_count to signal if more research needed
    """
    start_time = datetime.now()
    node_name = "research_node"

    try:
        planner_steps = state.get("planner_steps", [])
        
        # Validation: Ensure we have steps to execute
        if not planner_steps:
            error_msg = "No planner steps to execute"
            logger.warning(error_msg)
            return {
                "error_message": error_msg,
                "plan_approved": False,
                "processing_log": [{
                    "timestamp": start_time.isoformat(),
                    "node": node_name,
                    "action": "validation_failed",
                    "status": "error",
                    "details": error_msg
                }]
            }
        
        # ===== RESEARCH LOGIC =====
        # In production, this would execute each step (e.g., call search APIs, scrape, etc.)
        research_results = []
        failed_steps = []
        
        # Execute each planner step sequentially (safer for debugging)
        # Future: Could use asyncio.gather() for parallel execution
        for i, step in enumerate(planner_steps, 1):
            try:
                # Simulate research action (replace with real implementation)
                # In production: result = await search_api(step)
                result = f"[Result {i}] {step}"
                research_results.append(result)
                
            except Exception as step_error:
                # Partial failure: Log but continue
                failed_steps.append({
                    "step": step,
                    "error": str(step_error)
                })
                logger.warning(f"Step {i} failed: {step_error}")
        
        # ===== QUALITY GATE =====
        # Check if we have enough quality results
        quality_score = _evaluate_research_quality(
            query=state.get("query", ""),
            results=research_results,
            failed_steps_count=len(failed_steps)
        )
        
        # ===== LOG & RETURN =====
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "node": node_name,
            "action": "executed_research_steps",
            "status": "success" if not failed_steps else "partial",
            "steps_executed": len(planner_steps) - len(failed_steps),
            "steps_failed": len(failed_steps),
            "results_collected": len(research_results),
            "quality_score": quality_score,
            "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
        }
        logger.info(f"Research: executed {len(planner_steps)} steps, "
                   f"collected {len(research_results)} results, "
                   f"quality={quality_score:.2f}")
        
        return {
            "research_results": research_results,
            "iteration_count": state.get("iteration_count", 0) + 1,  # Track progress
            "quality_score": quality_score,
            "processing_log": [log_entry],
            "error_message": ""  # Success: no error
        }
        
    except Exception as e:
        # Outer exception handler: Catch unexpected errors
        error_msg = f"Research node failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        
        return {
            "error_message": error_msg,
            "research_results": [],
            "processing_log": [{
                "timestamp": datetime.now().isoformat(),
                "node": node_name,
                "action": "exception",
                "status": "error",
                "error": str(e),
                "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
            }]
        }




def _generate_research_plan(query: str, context: str = "") -> list[str]:
    """
    Generate research steps for a query.
    
    This is a placeholder using simple heuristics. In production, you'd call:
        response = await llm.agenerate(
            prompt=f"Break this research query into 3-5 specific search tasks: {query}"
        )
    
    The heuristic version helps us understand the flow without LLM dependencies.
    """
    # Extract key concepts from query using simple keyword analysis
    keywords = query.lower().split()
    
    # Generate search strategies (in real system: LLM would do this better)
    steps = [
        f"Search academic papers: {query}",
        f"Look for recent trends related to: {', '.join(keywords[:3])}",
        f"Find practical implementations/case studies",
        f"Identify any contradictions in findings"
    ]
    
    if context:
        steps.append(f"Filter results according to context: {context}")
    
    return steps


def _validate_plan(steps: list[str], original_query: str) -> list[str]:
    """
    Check if the generated plan has obvious hallucinations.
    
    Returns list of hallucination flags (empty if plan is valid).
    
    Production checks:
    - Are steps related to the original query?
    - Are there obvious contradictions?
    - Is it too vague or too specific?
    """
    flags = []
    
    # Check 1: Avoid completely empty plans
    if not steps or all(len(s.strip()) == 0 for s in steps):
        flags.append("Empty plan generated")
        return flags
    
    # Check 2: Avoid duplicate steps (hallucination: repeating the same idea)
    unique_steps = set(s.strip().lower() for s in steps)
    if len(unique_steps) < len(steps):
        flags.append(f"Plan has {len(steps) - len(unique_steps)} duplicate steps")
    
    # Check 3: Basic sanity check (all steps should have some minimum content)
    min_length = 10
    short_steps = [s for s in steps if len(s.strip()) < min_length]
    if len(short_steps) > len(steps) / 2:  # More than half are too short
        flags.append(f"{len(short_steps)} steps are too vague")
    
    return flags


def _evaluate_research_quality(
    query: str,
    results: list[str],
    failed_steps_count: int = 0
) -> float:
    """
    Score the quality of research results.
    
    Returns: 0.0-1.0 confidence score
    
    Factors considered:
    - Number of results collected (more is better, up to a limit)
    - Failed steps (reduce score if some steps failed)
    - Result relevance (simple: did we get results?)
    
    Production version would:
    - Use semantic similarity to query
    - Check for source credibility
    - Detect contradictions between sources
    - Use ML model for relevance scoring
    """
    score = 0.5  # Start at baseline
    
    # Factor 1: How many results did we collect?
    # Ideal: 3-5 results per search. Too few = incomplete, too many = noise
    result_count = len(results)
    if 3 <= result_count <= 10:
        score += 0.3
    elif result_count > 10:
        score += 0.2  # Too many, probably low quality
    elif result_count > 0:
        score += 0.1  # Few results, but not zero
    
    # Factor 2: Did any steps fail?
    # Reduce score if we couldn't execute all steps
    if failed_steps_count > 0:
        score -= (0.1 * failed_steps_count)
    
    # Factor 3: Query complexity (rough heuristic)
    # Complex queries (longer) need more results to satisfy
    query_length = len(query.split())
    if query_length > 10 and result_count < 5:
        score -= 0.1
    
    # Clamp to [0.0, 1.0]
    return max(0.0, min(1.0, score))

