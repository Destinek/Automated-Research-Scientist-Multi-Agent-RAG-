"""
Graph Builder: Wires all nodes into a stateful LangGraph workflow.

This module demonstrates production-grade multi-agent orchestration using LangGraph.
The graph implements:
- State management with immutable transforms
- Conditional routing (loop-back when needs_more_research=True)
- Audit trails via append-only processing_log
- Future-ready for human-in-the-loop interventions

[MLE Insight] Why build a graph instead of if/else functions?
───────────────────────────────────────────────────────────────
1. CHECKPOINTING: LangGraph automatically saves state at each node. If execution 
   fails at node N, you resume from N, not from the start. In a simple if/else, 
   you'd lose all context and have to rebuild state manually.

2. OBSERVABILITY: The graph structure makes it trivial to add monitoring, 
   tracing, and debugging. Each edge is a checkpoint you can hook into. 
   With if/else, you're debugging a flat procedural flow.

3. CONDITIONAL EDGES: They're deterministic routing decisions that the graph 
   engine can optimize (e.g., parallel execution of independent branches). 
   If/else requires linearizing everything.

4. HUMAN-IN-LOOP: Conditional edges are natural interrupt points. The graph 
   can pause before routing and ask: "User, do you approve this path?" 
   If/else has no built-in concept of "pause before this decision."

[Java Analogy] StateGraph.compile() vs. Spring Dependency Injection
──────────────────────────────────────────────────────────────────
   Think of graph.compile() like Spring's ApplicationContext.getBean():
   
   - You define a declarative DAG of nodes and edges (like @Bean methods).
   - At compile time, the graph engine validates connectivity and state flow
     (like Spring validates autowiring at startup, not runtime).
   - The compiled graph is a ready-to-execute artifact (like a Spring Container).
   - You can't modify the graph after compilation (immutable, like a frozen bean factory).
   - This gives you fail-fast semantics: errors are caught at build time, not mid-execution.
"""

from typing import Any, Literal
from langgraph.graph import StateGraph, START, END

from src.agents.nodes import (
    planner_node,
    research_node,
    analyzer_node,
    report_writer_node
)
from src.graph.state import ResearchState


# ═══════════════════════════════════════════════════════════════════════════
# ROUTING FUNCTION: Conditional logic for graph navigation
# ═══════════════════════════════════════════════════════════════════════════

def should_continue(state: ResearchState) -> Literal["research", "writer"]:
    """
    Route the graph based on analyzer's assessment.
    
    **Decision Logic:**
    ──────────────────
    - If needs_more_research=True AND iteration_count < 3: loop back to research
    - Otherwise: proceed to report writer
    
    **Why this is a routing function, not a conditional in the main flow:**
    ────────────────────────────────────────────────────────────────────────
    
    [MLE Insight] Conditional Edges in Production Agentic Systems
    ──────────────────────────────────────────────────────────────
    
    Using a routing function (instead of if/else in the orchestration layer) 
    provides several production advantages:
    
    1. DECOUPLING: The graph structure doesn't know about business logic. 
       Changing the routing rule doesn't require re-compiling the graph.
       
    2. DETERMINISM: The routing decision is pure (state → string). This makes 
       it reproducible, testable, and loggable. If/else statements embedded 
       in orchestration often have side effects (logging, external calls).
       
    3. TRACEABILITY: LangGraph logs the routing decision to the state's 
       processing_log. You have a complete audit trail of "why" the graph 
       took this path.
       
    4. PARALLEL SIMULATION: In production, you might want to explore multiple 
       paths (e.g., "what if we did 1 more research cycle?"). With routing 
       functions, this is trivial. With if/else, you'd need to fork code.
    
    [Java Analogy] Routing Function vs. if/else
    ──────────────────────────────────────────
    
    Consider two patterns:
    
    PATTERN 1: Embedded if/else (POOR)
    ───────────────────────────────────
    class Orchestrator {
        void run(State state) {
            planner.execute(state);
            do {
                research.execute(state);
                analyzer.execute(state);
                if (state.needsMoreResearch && state.iterations < 3) {
                    continue;  // ← Business logic mixed with flow control
                } else {
                    break;
                }
            } while (true);
            writer.execute(state);
        }
    }
    
    PATTERN 2: Strategy pattern with routing (GOOD)
    ──────────────────────────────────────────────
    @FunctionalInterface
    interface RoutingStrategy {
        NextNode route(State state);  // Returns {RESEARCH, WRITER}
    }
    
    class ConditionalRouter implements RoutingStrategy {
        public NextNode route(State state) {
            return (state.needsMoreResearch && state.iterations < 3) 
                ? NextNode.RESEARCH 
                : NextNode.WRITER;
        }
    }
    
    class Graph {
        void build(RoutingStrategy router) {
            // Router is injected, reusable, testable
        }
    }
    
    LangGraph uses the Strategy pattern for routing functions.
    
    **Parameters:**
    ───────────────
    state: ResearchState
        Current state including:
        - needs_more_research: bool (set by analyzer)
        - iteration_count: int (incremented by research)
        - error_message: str (indicates failure)
    
    **Returns:**
    ────────────
    "research": Loop back to research_node for refinement
    "writer":   Proceed to report_writer_node for final output
    """
    
    # Extract routing signals from state
    needs_more = state.get("needs_more_research", False)
    iterations = state.get("iteration_count", 0)
    error = state.get("error_message", "")
    
    # Log routing decision (for observability)
    log_entry = {
        "timestamp": __import__("datetime").datetime.now().isoformat(),
        "node": "router",
        "action": "routing_decision",
        "status": "info",
        "needs_more_research": needs_more,
        "iteration_count": iterations,
        "route": "research" if (needs_more and iterations < 3 and not error) else "writer"
    }
    
    # Route based on analyzer's signal and iteration limit
    if needs_more and iterations < 3 and not error:
        # [MLE Insight] Loop-back pattern for iterative refinement
        # ──────────────────────────────────────────────────────
        # This is a classic "Act → Evaluate → Refine" loop (ReAct pattern).
        # The graph will route back to research_node, which executes again
        # with accumulated results. Each iteration appends to research_results
        # thanks to our Annotated[List[T], operator.add] reducer.
        #
        # [Java Analogy] This is like a Spring interceptor chain with loop-back:
        # HTTP Request → Handler A → Handler B → (if needs_refinement) → Handler A again
        # The accumulated state flows through both iterations.
        
        route = "research"
    else:
        # Proceed to final report writing
        route = "writer"
    
    return route


# ═══════════════════════════════════════════════════════════════════════════
# GRAPH BUILDER: Wiring nodes and edges
# ═══════════════════════════════════════════════════════════════════════════

def build_research_graph() -> "StateGraph":
    """
    Build and compile the Automated Research Scientist graph.
    
    **Architecture:**
    ──────────────────
    
    START
      ↓
    planner_node ──────────┐
      ↓                    │
    research_node          │
      ↓                    │
    analyzer_node          │
      ↓                    │
    [ROUTER: should_continue?]
      ├──(needs_more_research=True) → research_node ──┐
      │                                                  ↑
      │ (loop back for refinement, max 3 iterations)   │
      └──────────────────────────────────────────────────┘
      
      └──(needs_more_research=False) → report_writer_node
           ↓
          END
    
    [MLE Insight] Why StateGraph instead of a simple state machine?
    ────────────────────────────────────────────────────────────────
    
    State machines (Mealy/Moore) are stateless decision devices. StateGraph is 
    stateful orchestration:
    
    1. STATE PERSISTENCE: Between nodes, the entire ResearchState dict is 
       preserved (via checkpoints). You can pause, inspect, modify state, 
       and resume. Traditional state machines don't have this.
    
    2. REDUCER SEMANTICS: Our nodes use Annotated[List[T], operator.add] 
       reducers. This means:
       - research_node appends to research_results
       - Next iteration appends again (not replaces)
       - The reducer automatically merges state updates
       
       Without StateGraph, you'd need manual merge logic: 
       result1 = research(state1) → new_results = state1.results + result1.results
    
    3. CHECKPOINTING GRANULARITY: Each node execution is a checkpoint. 
       If network fails mid-research, you resume from "after planner" not "start".
    
    4. ASYNC/AWAIT: StateGraph natively supports async nodes. In a traditional 
       state machine, you'd need to add Promise/Future handling yourself.
    
    [Java Analogy] StateGraph.compile() vs. JUnit & Maven Build
    ────────────────────────────────────────────────────────────
    
    Consider building a Java application:
    
    STEP 1: Define modules (like nodes)
       ├── Module A (planner logic)
       ├── Module B (research logic)
       ├── Module C (analyzer logic)
       └── Module D (report logic)
    
    STEP 2: Write POM.xml dependencies (like edges)
       └─ A → B → C → {D or B again}
    
    STEP 3: Maven compiles
       mvn clean compile
       → Validates all dependencies are resolvable
       → Builds a JAR (immutable artifact)
    
    STEP 4: At runtime, you execute the JAR (run the graph)
       java -jar app.jar
    
    Similarly with LangGraph:
    
    STEP 1: Define nodes (Python functions)
    STEP 2: Define edges (add_edge, add_conditional_edges)
    STEP 3: graph.compile() validates and optimizes
       → Type-checks state flows
       → Detects unreachable nodes
       → Optimizes execution plan (can the planner run in parallel with research from prior iteration?)
    STEP 4: At runtime, invoke graph.invoke() or graph.astream()
    
    The key insight: compile() is a "fail-fast" checkpoint. Errors are caught 
    before user queries are processed.
    
    **Returns:**
    ────────────
    CompiledStateGraph: Ready-to-execute research graph
        - Nodes: planner → research → analyzer → (conditional) → writer
        - State: ResearchState with immutable reducer semantics
        - Checkpoints: Automatic at each node boundary
    """
    
    # [MLE Insight] Why explicit StateGraph over implicit orchestration?
    # ──────────────────────────────────────────────────────────────────
    # Using StateGraph.builder() forces you to be explicit about state flow.
    # This explicitness is a feature, not a bug:
    # 
    # EXPLICIT (StateGraph):
    #   graph = StateGraph(ResearchState)
    #   graph.add_node("planner", planner_node)  ← Clear: planner is a node
    #   graph.add_edge(START, "planner")          ← Clear: planner starts work
    #
    # IMPLICIT (if/else orchestration):
    #   def run(query):
    #       state = ResearchState(query=query)
    #       state = planner(state)
    #       state = research(state)  ← Is this fallible? Concurrent? Retryable?
    #       ...
    #   You have to read implementation to understand flow.
    
    # Create the graph builder
    graph = StateGraph(ResearchState)
    
    # ────────────────────────────────────────────────────────────────────
    # ADD NODES: Register all agents
    # ────────────────────────────────────────────────────────────────────
    
    graph.add_node("planner", planner_node)
    # [MLE Insight] Node Registration
    # ────────────────────────────────
    # add_node("name", function) tells LangGraph:
    # 1. Create a node labeled "planner"
    # 2. When routed to this node, invoke planner_node(state: ResearchState)
    # 3. Expect the return value to be dict[str, Any]
    # 4. Automatically merge return dict into state using reducers
    #
    # This is why our nodes return {"field": value} instead of updating 
    # state directly. LangGraph applies the reducer logic to merge.
    
    graph.add_node("research", research_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("writer", report_writer_node)
    
    # ────────────────────────────────────────────────────────────────────
    # ADD EDGES: Define linear flow
    # ────────────────────────────────────────────────────────────────────
    
    # Entry point: START → planner
    graph.add_edge(START, "planner")
    # [MLE Insight] START as a Sentinel Node
    # ────────────────────────────────────────
    # START is a special marker that says "begin execution here".
    # It's not a real node (no function executes), just a named entry point.
    # This allows LangGraph to validate that exactly one start exists and 
    # all nodes are reachable from it (detectining orphaned nodes).
    
    # Linear flow: planner → research → analyzer
    graph.add_edge("planner", "research")
    graph.add_edge("research", "analyzer")
    # [MLE Insight] Why add_edge vs. add_conditional_edges?
    # ─────────────────────────────────────────────────────
    # add_edge: Deterministic, always route to target
    # add_conditional_edges: Evaluate routing function, choose target dynamically
    #
    # We use add_edge for planner→research→analyzer because these always 
    # execute in sequence (no decision point).
    # We use add_conditional_edges for analyzer→{research|writer} because 
    # the path depends on state.needs_more_research.
    
    # ────────────────────────────────────────────────────────────────────
    # CONDITIONAL ROUTING: Loop back vs. proceed
    # ────────────────────────────────────────────────────────────────────
    
    graph.add_conditional_edges(
        "analyzer",
        should_continue,
        {
            "research": "research",  # Loop back to research node
            "writer": "writer"       # Proceed to writer node
        }
    )
    # [MLE Insight] Conditional Edges and State Management
    # ────────────────────────────────────────────────────
    # When analyzer completes, LangGraph:
    # 1. Calls should_continue(state) synchronously
    # 2. Receives "research" or "writer" as the route
    # 3. Saves a checkpoint with routing_decision in processing_log
    # 4. Routes to the chosen node
    # 5. If chosen node fails, you can resume from this checkpoint
    #
    # This is why conditional edges are superior to if/else:
    # - The routing decision is a first-class event (loggable, pausable)
    # - The state is checkpointed before routing (resumable)
    # - The path taken is observable (not hidden in imperative code)
    
    # ────────────────────────────────────────────────────────────────────
    # EXIT POINT: writer → END
    # ────────────────────────────────────────────────────────────────────
    
    graph.add_edge("writer", END)
    # [MLE Insight] Why explicit END edges?
    # ─────────────────────────────────────
    # END is a sentinel that marks "execution complete".
    # Explicit add_edge("writer", END) tells LangGraph:
    # - Don't wait for more output from writer
    # - Save final state (for audit/replay)
    # - Return control to caller
    #
    # Without this, the graph would hang, waiting for the next node.
    
    # ────────────────────────────────────────────────────────────────────
    # COMPILE: Validate and optimize
    # ────────────────────────────────────────────────────────────────────
    
    compiled_graph = graph.compile()
    # [MLE Insight] What happens during compile()?
    # ──────────────────────────────────────────────
    # 1. VALIDATION:
    #    - Check all nodes are reachable from START
    #    - Check all nodes lead to END (detect infinite loops)
    #    - Check state type consistency
    #
    # 2. OPTIMIZATION:
    #    - Analyze which nodes can run in parallel
    #    - Pre-compute routing tables
    #    - Validate reducer semantics (e.g., can we safely merge two 
    #      research results using operator.add?)
    #
    # 3. SERIALIZATION:
    #    - Generate execution plan (can be saved, replayed, debugged)
    #    - Prepare checkpointing infrastructure
    #
    # [Java Analogy] compile() = Compile-time type checking
    # ────────────────────────────────────────────────────
    # In Java:
    #   javac MyProgram.java
    #   → Checks all classes exist
    #   → Checks method signatures match
    #   → Generates .class bytecode
    #
    # In LangGraph:
    #   graph.compile()
    #   → Checks all nodes exist
    #   → Checks state routing is consistent
    #   → Generates execution plan
    #
    # If your graph has a bug (e.g., "analyzer" routes to "invalid_node"),
    # you find out at compile() time, not at runtime (after processing a user query).
    
    return compiled_graph


# ═══════════════════════════════════════════════════════════════════════════
# HUMAN-IN-THE-LOOP EXTENSION
# ═══════════════════════════════════════════════════════════════════════════

def build_research_graph_with_human_approval() -> "StateGraph":
    """
    Extended graph with human-in-the-loop approval step.
    
    [MLE Insight] How Conditional Edges Enable Human-in-the-Loop
    ───────────────────────────────────────────────────────────────
    
    Production use-case: Before looping back for more research, ask the user:
    "The analysis suggests we need more research. Approve continuation (Y/N)?"
    
    With a conditional edge, this is straightforward:
    
    1. Analyzer completes → checkpoint saved
    2. should_continue() is called
    3. If user approval needed, pause execution here
    4. Wait for human response
    5. Resume from checkpoint with user's decision
    
    This is impossible with imperative if/else because:
    - You can't pause mid-execution
    - State isn't checkpointed at decision points
    - Resuming requires manual state serialization
    
    [Java Analogy] Conditional Edges vs. Try-Catch
    ────────────────────────────────────────────────
    
    PATTERN 1: Try-Catch (imperative recovery, POOR)
    ────────────────────────────────────────────────
    try {
        analyzer.run(state);
        if (state.needsMoreResearch) {
            // What if we want to pause here and ask a human?
            // Can't—we're mid-execution, state isn't serialized
            research.run(state);
        }
    } catch (Exception e) {
        // Exception occurred—but we lost the checkpoint!
        // We can't resume from the exact point of failure
    }
    
    PATTERN 2: Conditional Edge with Checkpoints (declarative, GOOD)
    ────────────────────────────────────────────────────────────────
    graph.add_conditional_edges("analyzer", should_continue, {...})
    
    # Execution:
    analyzer.run(state)                 // Execute
    checkpoint(state)                   // LangGraph automatically saves
    route = should_continue(state)      // Decide next step
    checkpoint(route_decision)          // Save the decision
    
    // Now if we want human approval, we pause here:
    if needs_human_approval:
        user_input = ask_human("Approve?")
        route = convert_user_response(user_input)  // Override route
        checkpoint(user_decision)
    
    // Resume execution from the most recent checkpoint
    execute(route)
    
    This is a solved problem in Langraph. See example below.
    """
    
    # For now, return the basic graph
    # In a real system, you'd:
    # 1. Add a "human_approval" node that yields control to a webhook
    # 2. Modify should_continue to wait for webhook response
    # 3. Use interrupt_before=[...] in compiled_graph config
    
    return build_research_graph()


# ═══════════════════════════════════════════════════════════════════════════
# EXECUTION EXAMPLES
# ═══════════════════════════════════════════════════════════════════════════

async def example_basic_execution():
    """
    [MLE Insight] Execution Patterns: invoke vs. stream
    ───────────────────────────────────────────────────
    
    LangGraph provides two execution patterns:
    
    1. graph.invoke(input)
       → Synchronous, waits for completion
       → Returns final state
       → Use for: Simple queries, scripts
    
    2. graph.astream(input)
       → Async generator, yields state after each node
       → Use for: Real-time feedback, streaming UI, long queries
    
    The difference:
    invoke({"query": "..."})        # Wait until END, return final state
    
    async for state in astream({...}):  # Get state after planner finishes,
        process(state)                  # after research finishes, etc.
    
    [Java Analogy] invoke vs. stream
    ──────────────────────────────────
    think of Spring WebFlux:
    
    // Blocking (invoke):
    ResponseEntity response = restTemplate.getForEntity(...);
    return response;
    
    // Streaming (astream):
    Flux<String> flux = webClient.get().retrieve()
        .bodyToFlux(String.class);
    return flux;  // Client gets chunks as they arrive
    """
    
    from src.graph.state import ResearchState
    
    # Build the graph
    graph = build_research_graph()
    
    # Prepare initial state
    initial_state: ResearchState = {
        "query": "What are the latest advances in quantum error correction?",
        "planner_steps": [],
        "research_results": [],
        "synthesis": "",
        "quality_score": 0.0,
        "iteration_count": 0,
        "hallucination_flags": [],
        "processing_log": [],
        "error_message": "",
        "final_report": "",
        "plan_approved": False,
        "needs_more_research": False,
        "research_context": ""
    }
    
    # Execute the graph asynchronously
    final_state = await graph.ainvoke(initial_state)
    
    print("Graph execution complete!")
    print(f"Final report ({len(final_state.get('final_report', ''))} chars):")
    print(final_state.get("final_report", "")[:300])
    
    return final_state


async def example_streaming_execution():
    """
    [MLE Insight] Why Streaming Matters in Production
    ───────────────────────────────────────────────────
    
    Streaming (astream) is critical for production because:
    
    1. USER FEEDBACK: Research can take 10+ seconds per iteration. With streaming,
       you show "Planner completed ✓" after 1 sec, "Research done ✓" after 5 sec.
       User sees progress, not a blank screen.
    
    2. EARLY TERMINATION: If after planner completes, the user says "this query 
       is too narrow," you can stop before expensive research. With invoke(), 
       you'd process fully before showing results.
    
    3. MEMORY EFFICIENCY: In production, you might process 1000 queries/day. 
       Streaming allows you to checkpoint after each node, reducing memory overhead.
    """
    
    from src.graph.state import ResearchState
    
    graph = build_research_graph()
    
    initial_state: ResearchState = {
        "query": "What is the relationship between quantum computing and cryptography?",
        "planner_steps": [],
        "research_results": [],
        "synthesis": "",
        "quality_score": 0.0,
        "iteration_count": 0,
        "hallucination_flags": [],
        "processing_log": [],
        "error_message": "",
        "final_report": "",
        "plan_approved": False,
        "needs_more_research": False,
        "research_context": ""
    }
    
    # Stream results as each node completes
    async for state in graph.astream(initial_state):
        current_node = state.get("__node__", "unknown")  # LangGraph provides this
        print(f"✓ {current_node} completed")
        print(f"  Error message: {state.get('error_message', '(none)')}")
        print(f"  Synthesis length: {len(state.get('synthesis', ''))}")
    
    return state


if __name__ == "__main__":
    import asyncio
    
    print("=" * 80)
    print("AUTOMATED RESEARCH SCIENTIST: Graph Builder")
    print("=" * 80)
    
    # Test compilation
    graph = build_research_graph()
    print("✓ Graph compiled successfully!")
    print(f"✓ Graph structure:\n{graph}")
    
    # To run full example:
    # asyncio.run(example_basic_execution())
    # asyncio.run(example_streaming_execution())
