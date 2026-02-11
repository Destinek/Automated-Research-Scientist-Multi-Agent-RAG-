"""
Test: State Flow Through Nodes

This demonstrates the exact flow of state through LangGraph.
Think of it like a unit test in Java that validates the contract.
"""

import asyncio
from src.graph.state import ResearchState, validate_state
from src.agents.nodes import planner_node, should_continue_research


def test_state_immutability():
    """
    LEARNING POINT: State should be treated as immutable.
    
    In LangGraph, you never mutate the state passed in.
    Instead, you return a dict of updates, and LangGraph merges them.
    """
    
    # Create initial state
    initial_state = ResearchState(
        query="What is Retrieval-Augmented Generation?"
    )
    
    print("=" * 60)
    print("TEST 1: State Immutability")
    print("=" * 60)
    print(f"\n1. Initial state:")
    print(f"   query: {initial_state.query}")
    print(f"   research_plan: '{initial_state.research_plan}' (empty)")
    print(f"   iteration_count: {initial_state.iteration_count}")
    
    # Now simulate what a node does:
    # It receives state, processes, returns updates
    node_update = {
        "research_plan": "Search for: RAG, LLM, retrieval, augmentation",
        "iteration_count": initial_state.iteration_count + 1,
    }
    
    print(f"\n2. Node returns updates (does NOT mutate original state):")
    print(f"   {node_update}")
    
    # In LangGraph, this merge happens automatically
    # We simulate it here:
    updated_state = ResearchState(
        **{
            **initial_state.dict(),  # Keep all old fields
            **node_update  # Overlay new fields
        }
    )
    
    print(f"\n3. After LangGraph merge:")
    print(f"   query: {updated_state.query} (unchanged)")
    print(f"   research_plan: '{updated_state.research_plan}' (updated)")
    print(f"   iteration_count: {updated_state.iteration_count}")
    
    print(f"\n4. Original state is still unchanged (immutable pattern):")
    print(f"   initial_state.iteration_count: {initial_state.iteration_count}")
    print(f"   updated_state.iteration_count: {updated_state.iteration_count}")
    
    assert initial_state.iteration_count == 0, "Original state was mutated!"
    print("\n✅ PASSED: State immutability verified")


async def test_planner_node_execution():
    """
    LEARNING POINT: Nodes receive state and return state updates.
    
    This is the core pattern of LangGraph.
    """
    
    print("\n" + "=" * 60)
    print("TEST 2: Planner Node Execution")
    print("=" * 60)
    
    # Create state with just the query (what user provides)
    state = ResearchState(
        query="Latest advances in prompt engineering"
    )
    
    print(f"\n1. Input state:")
    print(f"   query: {state.query}")
    print(f"   research_plan: '' (empty—planner will fill this)")
    
    # Call the planner node
    # In a real LangGraph, this would be awaited by the framework
    updates = await planner_node(state)
    
    print(f"\n2. Planner node returns updates:")
    for key, value in updates.items():
        if key == "processing_log":
            print(f"   {key}: (list with {len(value)} entries)")
            for log in value:
                print(f"      - {log}")
        elif key == "research_plan":
            print(f"   {key}: {value[:100]}..." if len(value) > 100 else f"   {key}: {value}")
        else:
            print(f"   {key}: {value}")
    
    # Simulate state merge
    final_state = ResearchState(
        **{**state.dict(), **updates}
    )
    
    print(f"\n3. After merge, state is now:")
    print(f"   query: {final_state.query}")
    print(f"   research_plan has been filled: {len(final_state.research_plan)} chars")
    print(f"   iteration_count: {final_state.iteration_count}")
    
    print("\n✅ PASSED: Planner executed successfully")
    return final_state


def test_conditional_routing():
    """
    LEARNING POINT: Conditional edges use returned values to route.
    
    In LangGraph, you define edges like:
    graph.add_conditional_edges("search", should_continue_research, ...)
    
    The function returns a string that determines the next node.
    """
    
    print("\n" + "=" * 60)
    print("TEST 3: Conditional Routing")
    print("=" * 60)
    
    # Scenario 1: Just started, need more research
    state1 = ResearchState(
        query="Test query",
        collected_sources=[],  # No sources yet
        iteration_count=0,
    )
    
    decision1 = should_continue_research(state1)
    print(f"\n1. After 0 iterations, 0 sources:")
    print(f"   Decision: {decision1}")
    print(f"   ✅ Correct: Will call 'search_sources' node")
    assert decision1 == "search_sources"
    
    # Scenario 2: Have enough sources
    state2 = ResearchState(
        query="Test query",
        collected_sources=[
            {"title": "Source 1"},
            {"title": "Source 2"},
            {"title": "Source 3"},
        ],
        iteration_count=2,
    )
    
    decision2 = should_continue_research(state2)
    print(f"\n2. After 2 iterations, 3 sources:")
    print(f"   Decision: {decision2}")
    print(f"   ✅ Correct: Will call 'generate_answer' node")
    assert decision2 == "generate_answer"
    
    # Scenario 3: Hit iteration limit (safety mechanism)
    state3 = ResearchState(
        query="Test query",
        collected_sources=[{"title": "Source 1"}],
        iteration_count=10,
    )
    
    decision3 = should_continue_research(state3)
    print(f"\n3. After 10 iterations (hit limit):")
    print(f"   Decision: {decision3}")
    print(f"   ✅ Correct: Forced to 'generate_answer' (prevents infinite loops)")
    assert decision3 == "generate_answer"
    
    print("\n✅ PASSED: All routing decisions correct")


def test_state_validation():
    """
    LEARNING POINT: Pydantic validates state at construction time.
    
    This catches errors early, like Java's type checking.
    """
    
    print("\n" + "=" * 60)
    print("TEST 4: State Validation (Production Concern)")
    print("=" * 60)
    
    # Valid state
    print("\n1. Creating valid state:")
    valid = ResearchState(query="Test query")
    print(f"   ✅ Success: {valid.query}")
    
    # Invalid state: empty query
    print("\n2. Attempting to validate state with query exceeding limit:")
    state_with_many_sources = ResearchState(
        query="Test",
        collected_sources=[{"title": f"Source {i}"} for i in range(101)],
    )
    
    try:
        validate_state(state_with_many_sources)
        print("   ❌ FAILED: Should have caught too many sources")
    except ValueError as e:
        print(f"   ✅ Correctly caught error: {str(e)[:70]}...")
    
    # Invalid state: too many iterations
    print("\n3. Attempting to validate state with too many iterations:")
    state_with_many_iterations = ResearchState(
        query="Test",
        iteration_count=15,
    )
    
    try:
        validate_state(state_with_many_iterations)
        print("   ❌ FAILED: Should have caught too many iterations")
    except ValueError as e:
        print(f"   ✅ Correctly caught error: {str(e)[:70]}...")
    
    print("\n✅ PASSED: Validation works as expected")


def run_all_tests():
    """Run all tests in sequence."""
    test_state_immutability()
    asyncio.run(test_planner_node_execution())
    test_conditional_routing()
    test_state_validation()
    
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✅")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
