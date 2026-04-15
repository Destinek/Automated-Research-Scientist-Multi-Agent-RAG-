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
import os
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
        # Try LLM-based planning first, fall back to heuristic if unavailable.
        planner_steps = await _llm_generate_plan(query, research_context)
        if not planner_steps:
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
        # ┌──────────────────────────────────────────────────────────────────┐
        # │ RAG RETRIEVAL INTEGRATION POINT                                  │
        # │                                                                  │
        # │ This is where the pipeline shifts from heuristic placeholders    │
        # │ to real semantic search. For each planner step, we:              │
        # │                                                                  │
        # │ 1. EMBED the step text into a 384-dim vector                     │
        # │ 2. QUERY PGVector for semantically similar chunks                │
        # │ 3. STORE the step itself as a new chunk for future retrieval     │
        # │                                                                  │
        # │ If embeddings or PGVector are unavailable (not installed, DB     │
        # │ not running), we fall back to the original heuristic behavior.   │
        # │ This preserves backward compatibility with existing tests.       │
        # │                                                                  │
        # │ The retrieved chunks become part of research_results and flow    │
        # │ downstream to analyzer_node, where they are used for grounded    │
        # │ answering (see _grounded_synthesize).                            │
        # └──────────────────────────────────────────────────────────────────┘
        research_results = []
        failed_steps = []
        retrieved_chunks = []

        # --- Check tool availability (backward-compatibility guards) ---
        # These checks happen once at the top, not per-step, to avoid
        # redundant import attempts and connection checks in the loop.
        rag_available = False
        try:
            from src.tools.embeddings import is_available as embeddings_available
            from src.tools.vector_store import is_available as vector_available
            if embeddings_available() and await vector_available():
                rag_available = True
                logger.info("RAG tools available: using PGVector + embeddings for retrieval")
            else:
                logger.info("RAG tools not fully available: using heuristic fallback")
        except ImportError:
            logger.info("RAG tools not installed: using heuristic fallback")

        # Execute each planner step sequentially (safer for debugging)
        for i, step in enumerate(planner_steps, 1):
            try:
                if rag_available:
                    # ===== ENHANCED PATH: Fetch → Chunk → Store → Retrieve =====
                    from src.tools.embeddings import embed_text, embed_texts
                    from src.tools.vector_store import query_similar, store_chunks
                    from src.tools.fetchers import fetch_content
                    from src.tools.chunking import chunk_text

                    # Step A: Embed the planner step to query existing knowledge.
                    step_embedding = embed_text(step)

                    # Step B: Query PGVector for similar chunks from past runs.
                    # threshold=0.3 for high recall — analyzer filters quality.
                    similar_chunks = await query_similar(
                        query_embedding=step_embedding,
                        top_k=5,
                        threshold=0.3,
                    )
                    for chunk in similar_chunks:
                        retrieved_chunks.append({
                            "step": step,
                            "chunk_id": chunk["id"],
                            "similarity": chunk["similarity"],
                            "content_preview": chunk["content"][:100],
                        })

                    # Step C: Fetch real content for this step (Tavily or ArXiv).
                    # This is the key fix — instead of storing the step string,
                    # we fetch actual research content and store that instead.
                    fetched_sources = await fetch_content(step, max_results=3)

                    # Step D: Chunk, embed, and store the fetched content.
                    # Each source is split into ≤500-char chunks, embedded,
                    # and stored with metadata for traceability.
                    if fetched_sources:
                        chunks_to_store = []
                        for source in fetched_sources:
                            text_chunks = chunk_text(source["content"])
                            chunk_embeddings = embed_texts(text_chunks)
                            for chunk_text_val, embedding in zip(text_chunks, chunk_embeddings):
                                chunks_to_store.append({
                                    "content": chunk_text_val,
                                    "embedding": embedding,
                                    "metadata": {
                                        "query": state.get("query", ""),
                                        "step_index": i,
                                        "iteration": state.get("iteration_count", 0),
                                        "source": source["source"],
                                        "title": source["title"],
                                        "url": source["url"],
                                    },
                                })
                        if chunks_to_store:
                            await store_chunks(chunks_to_store)
                            logger.info(
                                f"Step {i}: stored {len(chunks_to_store)} content chunks "
                                f"from {len(fetched_sources)} sources"
                            )

                    # Step E: Format the result with fetched content + past chunks.
                    result_parts = [f"[Result {i}] {step}\n"]

                    if fetched_sources:
                        result_parts.append(f"Fetched {len(fetched_sources)} sources:")
                        for j, src in enumerate(fetched_sources):
                            preview = src["content"][:300]
                            result_parts.append(
                                f"  [Source {j+1} ({src['source']}): {src['title']}]\n"
                                f"  {preview}..."
                            )

                    if similar_chunks:
                        result_parts.append(f"\nRelevant past findings ({len(similar_chunks)} chunks):")
                        for chunk in similar_chunks:
                            result_parts.append(
                                f"  [similarity={chunk['similarity']:.2f}]: "
                                f"{chunk['content'][:150]}"
                            )

                    if not fetched_sources and not similar_chunks:
                        result_parts.append("(No content fetched and no past chunks found)")

                    result = "\n".join(result_parts)
                else:
                    # ===== FALLBACK PATH: Original Heuristic =====
                    # When RAG tools are not available (no DB, no model),
                    # use the original simulated result. This ensures existing
                    # tests pass without any infrastructure.
                    result = f"[Result {i}] {step}"

                research_results.append(result)

            except Exception as step_error:
                # Partial failure: Log but continue with remaining steps.
                # This is critical for resilience — if step 3 fails (e.g., DB
                # timeout), we don't lose steps 1-2's results.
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
        
        result_dict = {
            "research_results": research_results,
            "iteration_count": state.get("iteration_count", 0) + 1,  # Track progress
            "quality_score": quality_score,
            "processing_log": [log_entry],
            "error_message": ""  # Success: no error
        }
        # Include retrieved chunks in state for audit trail (only if RAG was used)
        if retrieved_chunks:
            result_dict["retrieved_chunks"] = retrieved_chunks
        return result_dict
        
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

async def analyzer_node(state: ResearchState) -> dict[str, Any]:
    """
    Analyze research results and synthesize intermediate findings.
    
    Pattern: Analyze → Synthesize → Quality Check → Route Decision
    
    **Why this node matters:**
    ──────────────────────────
    We have raw research results. Now we need to make sense of them.
    This is the "T" (Thinking) in ReAct.
    
    This node:
    1. Analyzes collected results for relevance and contradictions
    2. Synthesizes an intermediate summary of findings
    3. Scores the quality of synthesis (0.0-1.0 confidence)
    4. Signals if we need MORE research or can WRITE REPORT
    
    **Returns:**
        - synthesis: Intermediate summary of findings
        - quality_score: Confidence in synthesis (0.0-1.0)
        - needs_more_research: Boolean routing signal
        - processing_log: Detailed analysis log
        - error_message: If analysis failed
        
    **Production Insights:**
    
    The routing decision (needs_more_research) depends on:
    - Do we have minimum required results?
    - Is the quality score high enough?
    - Are there unresolved contradictions?
    - How many iterations have we done?
    
    This prevents infinite loops while ensuring research quality.
    """
    
    start_time = datetime.now()
    node_name = "analyzer_node"

    try:
        research_results = state.get("research_results", [])
        query = state.get("query", "")
        iteration_count = state.get("iteration_count", 0)
        
        # Validation: Ensure we have results to analyze
        if not research_results:
            error_msg = "No research results to analyze"
            logger.warning(error_msg)
            return {
                "error_message": error_msg,
                "synthesis": "",
                "quality_score": 0.0,
                "needs_more_research": False,
                "processing_log": [{
                    "timestamp": start_time.isoformat(),
                    "node": node_name,
                    "action": "validation_failed",
                    "status": "error",
                    "details": error_msg
                }]
            }
        
        # ===== ANALYSIS LOGIC =====
        # Check for contradictions (simple heuristic)
        contradictions = _detect_contradictions(research_results)

        # ===== SYNTHESIS (Grounded Answering → Heuristic Fallback) =====
        # Try grounded synthesis first (LLM-based, requires OPENAI_API_KEY).
        # If unavailable or fails, fall back to heuristic aggregation.
        # See _grounded_synthesize docstring for why grounding matters.
        synthesis = await _grounded_synthesize(research_results, query)
        if not synthesis:
            synthesis = _synthesize_findings(research_results, query)
        
        # ===== QUALITY SCORING =====
        # Score based on multiple factors
        quality_score = _score_synthesis_quality(
            research_results=research_results,
            contradictions=contradictions,
            iteration_count=iteration_count,
            synthesis=synthesis
        )
        
        # ===== ROUTING DECISION =====
        # Should we do more research or proceed to report writing?
        needs_more_research = _should_continue_research(
            quality_score=quality_score,
            num_results=len(research_results),
            iteration_count=iteration_count,
            contradictions_found=len(contradictions)
        )
        
        # ===== LOG & RETURN =====
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "node": node_name,
            "action": "analyzed_and_synthesized",
            "status": "success",
            "results_analyzed": len(research_results),
            "contradictions_found": len(contradictions),
            "quality_score": quality_score,
            "needs_more_research": needs_more_research,
            "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
        }
        logger.info(f"Analyzer: {len(research_results)} results, quality={quality_score:.2f}, "
                   f"needs_more={needs_more_research}, contradictions={len(contradictions)}")
        
        return {
            "synthesis": synthesis,
            "quality_score": quality_score,
            "needs_more_research": needs_more_research,
            "hallucination_flags": contradictions,  # Append contradictions to flags
            "processing_log": [log_entry],
            "error_message": ""  # Success: no error
        } 
        
    except Exception as e:
        # Outer exception handler: Catch unexpected errors
        error_msg = f"Analyzer node failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        
        return {
            "error_message": error_msg,
            "synthesis": "",
            "quality_score": 0.0,
            "needs_more_research": False,
            "processing_log": [{
                "timestamp": datetime.now().isoformat(),
                "node": node_name,
                "action": "exception",
                "status": "error",
                "error": str(e),
                "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
            }]
        }


async def report_writer_node(state: ResearchState) -> dict[str, Any]:
    """
    Final node: Takes synthesis and writes the final report.
    
    Pattern: Write → Validate → Return
    
    **Why this node matters:**
    ──────────────────────────
    This is the culmination of all previous work. We take the synthesis and
    produce a final report for the user.
    
    In production, this would:
    - Call an LLM to write a polished report
    - Include citations from research_results
    - Ensure the report is coherent and answers the original query
    
    For now, it's a simple pass-through to demonstrate flow.
    """
    
    start_time = datetime.now()
    node_name = "report_writer_node"
    
    try:
        synthesis = state.get("synthesis", "")
        query = state.get("query", "")
        
        # Validation: Ensure we have synthesis to write from
        if not synthesis or len(synthesis.strip()) < 20:  # Require minimum content
            error_msg = f"Synthesis too weak to write report (length={len(synthesis)})"
            logger.warning(error_msg)
            return {
                "error_message": error_msg,
                "final_report": "",
                "processing_log": [{
                    "timestamp": start_time.isoformat(),
                    "node": node_name,
                    "action": "validation_failed",
                    "status": "error",
                    "details": error_msg
                }]
            }
        
        # ===== REPORT WRITING LOGIC =====
        final_report = await _llm_write_report(query, synthesis)
        if not final_report:
            final_report = f"Final Report for Query: {query}\n\n{synthesis}"
        
        # ===== LOG & RETURN =====
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "node": node_name,
            "action": "wrote_final_report",
            "status": "success",
            "report_length": len(final_report),
            "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
        }
        logger.info(f"Report Writer: wrote final report of length {len(final_report)}")
        
        return {
            "final_report": final_report,
            "processing_log": [log_entry],
            "error_message": ""  # Success: no error
        }

        
    except Exception as e:
        # Outer exception handler: Catch unexpected errors
        error_msg = f"Report writer node failed: {str(e)}"
        logger.error(error_msg, exc_info=True)         
        return {
            "error_message": error_msg,
            "final_report": "",
            "processing_log": [{
                "timestamp": datetime.now().isoformat(),
                "node": node_name,
                "action": "exception",
                "status": "error",
                "error": str(e),
                "execution_ms": (datetime.now() - start_time).total_seconds() * 1000
            }]
        }


async def _llm_generate_plan(query: str, context: str = "") -> list[str]:
    """
    Use GPT-4o-mini to decompose a research query into focused search steps.

    Returns a list of 4-5 specific search queries, or an empty list if the
    API key is absent or the call fails (caller falls back to heuristic).
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return []

    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, api_key=api_key)

        context_line = f"\nAdditional context: {context}" if context else ""
        prompt = (
            "You are a research planner. Break the following research question into "
            "4-5 specific, focused search queries that together will give comprehensive coverage.\n\n"
            "Rules:\n"
            "- Each query should be a self-contained search string (not a sentence or instruction)\n"
            "- Vary the angle: cover overview, recent advances, applications, and limitations\n"
            "- Be specific — avoid generic terms like 'research' or 'studies'\n"
            "- Output ONLY the queries, one per line, no numbering or bullet points\n\n"
            f"Research question: {query}{context_line}\n\n"
            "Search queries:"
        )

        response = await llm.ainvoke(prompt)
        lines = [l.strip() for l in response.content.strip().splitlines() if l.strip()]

        if lines:
            logger.info(f"LLM planner generated {len(lines)} steps for: {query[:60]}")
            return lines

    except Exception as e:
        logger.warning(f"LLM planner failed, falling back to heuristic: {e}")

    return []


def _generate_research_plan(query: str, context: str = "") -> list[str]:
    """
    Generate research steps for a query.

    Each step is a focused search query derived from the original. All steps
    carry the core topic so that ArXiv/Tavily fetches return relevant content.

    In production this would be replaced by an LLM call:
        response = await llm.agenerate(
            prompt=f"Break this research query into 3-5 specific search tasks: {query}"
        )
    """
    # Strip filler words to extract the core topic for sub-queries
    filler = {"what", "are", "the", "how", "does", "do", "is", "a", "an",
              "of", "in", "to", "and", "for", "with", "on", "by", "from"}
    core_words = [w for w in query.split() if w.lower() not in filler]
    core_topic = " ".join(core_words) if core_words else query

    steps = [
        f"{query}",
        f"recent advances {core_topic}",
        f"practical applications {core_topic}",
        f"challenges limitations {core_topic}",
    ]

    if context:
        steps.append(f"{core_topic} {context}")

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


def _detect_contradictions(results: list[str]) -> list[str]:
    """
    Detect obvious contradictions or suspicious patterns in results.
    
    Returns: List of detected contradictions/flags
    
    Simple heuristics (production would use ML/semantic analysis):
    - Exact duplicate results
    - Results that explicitly contradict each other
    - Results that are clearly off-topic
    
    Production version would:
    - Use semantic similarity (embeddings)
    - Fact-check claims against knowledge bases
    - Detect hallucinated citations
    """
    flags = []
    
    if not results:
        return flags
    
    # Check 1: Exact duplicates
    unique_results = set(r.strip().lower() for r in results)
    if len(unique_results) < len(results):
        dup_count = len(results) - len(unique_results)
        flags.append(f"Found {dup_count} duplicate results")
    
    # Check 2: Contradictory keywords (simple pattern matching)
    contradiction_pairs = [
        ("always", "never"),
        ("increase", "decrease"),
        ("support", "contradict"),
        ("confirm", "deny")
    ]
    
    for result in results:
        result_lower = result.lower()
        for pos, neg in contradiction_pairs:
            if pos in result_lower and any(neg in r.lower() for r in results if r != result):
                flags.append(f"Potential contradiction: '{pos}' vs '{neg}'")
                break
    
    # Check 3: Very short results might be incomplete
    short_results = [r for r in results if len(r.split()) < 3]
    if len(short_results) > len(results) / 2:
        flags.append(f"{len(short_results)} results are too brief")
    
    return flags


async def _grounded_synthesize(results: list[str], query: str) -> str:
    """
    ============================================================================
    GROUNDED ANSWERING: LLM Synthesis Constrained to Retrieved Evidence
    ============================================================================

    WHAT IS GROUNDED ANSWERING?
    ---------------------------
    Grounded answering means instructing the LLM to ONLY use information that
    is explicitly present in the provided context (the retrieved chunks). The
    LLM must not draw on its training data to fill in gaps.

    Compare the two approaches:

    UNGROUNDED (dangerous for RAG):
        Prompt: "Summarize these findings about quantum computing."
        LLM response: "Quantum computing uses qubits which leverage superposition
        and entanglement. Google achieved quantum supremacy in 2019..."
        ^ Some of this may come from training data, NOT from your retrieved chunks.
        ^ You can't verify the claims. The LLM may hallucinate confidently.

    GROUNDED (what we do here):
        Prompt: "Summarize ONLY what is stated in the following findings. If the
        findings don't address something, say 'insufficient evidence in sources.'"
        LLM response: "According to Finding 1, quantum computing research has
        focused on error correction [Finding 1]. The sources do not address
        recent industry milestones — insufficient evidence in sources."
        ^ Every claim traces back to a numbered source.
        ^ Gaps are acknowledged, not filled with hallucinations.

    WHY DOES THIS MATTER FOR RAG RELIABILITY?
    ------------------------------------------
    The whole point of RAG (Retrieval-Augmented Generation) is to give the LLM
    ACCESS to specific, up-to-date, or private information. If the LLM ignores
    the retrieved context and generates from its training data instead, you've
    gained nothing from the retrieval step — you've just added latency and cost.

    Grounded answering ensures:
    1. VERIFIABILITY: Every claim in the output can be traced to a source.
    2. FRESHNESS: The output reflects the retrieved data, not stale training data.
    3. HONESTY: When sources are insufficient, the LLM says so (rather than
       fabricating plausible-sounding answers).
    4. TRUST: Users can check the cited findings to verify the summary.

    WHEN IS IT USED IN THIS PIPELINE?
    ----------------------------------
    This function is called by analyzer_node to synthesize research_results.
    If OPENAI_API_KEY is not set, it returns an empty string, and the caller
    falls back to the heuristic _synthesize_findings() function below.

    # DECISION: We use gpt-4o-mini (not gpt-4o) because synthesis quality
    # is adequate for this task and it costs ~10x less. For production use
    # with complex multi-document synthesis, consider upgrading to gpt-4o.
    ============================================================================
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        # No API key configured — signal caller to use heuristic fallback.
        # This is the backward-compatibility path.
        return ""

    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.0,  # Deterministic output — no creative sampling
            api_key=api_key,
        )

        # Build the context block from all research results.
        # Each result is numbered so the LLM can cite them in its response.
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[Finding {i}]:\n{result}")
        context = "\n\n".join(context_parts)

        # The grounded answering prompt. Three critical instructions:
        # 1. ONLY use information from the findings (no training data)
        # 2. Cite finding numbers for every claim
        # 3. Explicitly state when evidence is insufficient
        prompt = (
            "You are a research analyst. Synthesize the following research "
            "findings into a coherent summary that answers the research question.\n\n"
            "CRITICAL INSTRUCTIONS — you must follow all three:\n"
            "1. ONLY use information explicitly stated in the findings below. "
            "Do NOT add information from your training data.\n"
            "2. Cite which finding supports each claim using [Finding N] notation.\n"
            "3. If the findings do not contain enough information to answer a "
            "sub-question, explicitly state 'Insufficient evidence in sources' "
            "rather than speculating.\n\n"
            f"Research Question: {query}\n\n"
            f"Findings:\n{context}\n\n"
            "Synthesized Summary:"
        )

        response = await llm.ainvoke(prompt)
        synthesis = response.content

        if synthesis and len(synthesis.strip()) > 20:
            logger.info(f"Grounded synthesis produced ({len(synthesis)} chars)")
            return synthesis
        else:
            logger.warning("Grounded synthesis returned empty/too-short response")
            return ""

    except Exception as e:
        logger.warning(f"Grounded synthesis failed, will fall back to heuristic: {e}")
        return ""


async def _llm_write_report(query: str, synthesis: str) -> str:
    """Write a polished final report from the synthesis using GPT-4o-mini."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return ""

    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, api_key=api_key)

        prompt = (
            "You are a research report writer. Write a clear, well-structured research report "
            "based on the synthesis below. The report should:\n"
            "1. Open with a concise executive summary answering the research question\n"
            "2. Present key findings in organised sections with headers\n"
            "3. Include a conclusions section\n"
            "4. Be written in plain English suitable for a technical audience\n\n"
            f"Research Question: {query}\n\n"
            f"Synthesis:\n{synthesis}\n\n"
            "Report:"
        )

        response = await llm.ainvoke(prompt)
        return response.content

    except Exception as e:
        logger.warning(f"LLM report writing failed, using synthesis directly: {e}")
        return ""


def _synthesize_findings(results: list[str], query: str) -> str:
    """
    Synthesize research results into a coherent summary.

    This is the HEURISTIC FALLBACK used when:
    - OPENAI_API_KEY is not set (no LLM available)
    - The grounded synthesis call fails (API error, timeout, etc.)

    In production with an API key, _grounded_synthesize() runs first.
    This function only runs if that returns empty.

    In production, this would:
    - Call an LLM to summarize findings
    - Extract key insights
    - Note areas of agreement and disagreement
    - Cite sources
    
    For now: Simple aggregation with structure
    """
    if not results:
        return ""
    
    # Group results by relevance (simple heuristic)
    summary_parts = [
        f"Research Summary based on {len(results)} sources:",
        "",
        "Key Findings:",
    ]
    
    for i, result in enumerate(results[:5], 1):  # Limit to first 5
        summary_parts.append(f"  {i}. {result[:100]}...")
    
    if len(results) > 5:
        summary_parts.append(f"  ... and {len(results) - 5} more findings")
    
    summary_parts.extend([
        "",
        "Analysis Status: Awaiting deeper synthesis (LLM integration pending)"
    ])
    
    return "\n".join(summary_parts)


def _score_synthesis_quality(
    research_results: list[str],
    contradictions: list[str],
    iteration_count: int,
    synthesis: str
) -> float:
    """
    Score the quality of the synthesized findings.
    
    Returns: 0.0-1.0 confidence score
    
    Factors:
    - Number of results (more data = more confidence)
    - Contradictions found (fewer = higher confidence)
    - Iteration count (early iterations = less confidence)
    - Synthesis completeness (length indicates thoroughness)
    """
    score = 0.5
    
    # Factor 1: Result count
    result_count = len(research_results)
    if result_count >= 5:
        score += 0.3
    elif result_count >= 3:
        score += 0.2
    elif result_count >= 1:
        score += 0.1
    
    # Factor 2: Contradictions reduce confidence
    if contradictions:
        score -= (0.1 * min(len(contradictions), 3))  # Penalize up to 3 contradictions
    
    # Factor 3: Iteration count
    # Earlier iterations = less confident. After 3+ iterations, assume good research
    if iteration_count >= 3:
        score += 0.1  # We've done thorough research
    elif iteration_count >= 2:
        score += 0.05
    
    # Factor 4: Synthesis completeness
    synthesis_length = len(synthesis.split())
    if synthesis_length > 100:
        score += 0.1
    elif synthesis_length > 50:
        score += 0.05
    
    return max(0.0, min(1.0, score))


def _should_continue_research(
    quality_score: float,
    num_results: int,
    iteration_count: int,
    contradictions_found: int
) -> bool:
    """
    Decide if we should do more research or proceed to report writing.
    
    **This is a CRITICAL routing decision** - it determines if we loop back
    to planner or move forward to report writer.
    
    Heuristics:
    1. MINIMUM threshold: quality_score >= 0.6 (basic confidence)
    2. SATURATION check: num_results >= 5 (enough data)
    3. MAX iterations: iteration_count < 5 (prevent infinite loops)
    4. CONTRADICTION check: contradictions_found < 3 (allow some disagreement)
    
    Production version would consider:
    - User satisfaction signals
    - Query complexity
    - Information retrieval metrics (precision/recall)
    - Cost constraints (API budgets)
    """
    
    # Hard stop: If we've done too many iterations, stop researching
    max_iterations = 5
    if iteration_count >= max_iterations:
        logger.warning(f"Hit iteration limit ({max_iterations}). Stopping research.")
        return False
    
    # Minimum quality threshold: Need at least baseline confidence
    min_quality = 0.6
    if quality_score >= min_quality:
        # We have decent quality, but check other factors
        
        # If we have enough results AND low contradictions, we're done
        if num_results >= 5 and contradictions_found < 2:
            return False
        
        # If we have very high quality, we're definitely done
        if quality_score >= 0.8:
            return False
    
    # Otherwise, we need more research
    return True

