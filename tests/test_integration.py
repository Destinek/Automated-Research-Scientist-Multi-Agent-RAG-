"""
Integration Test: ResearchState + Planner Node

This demonstrates how the state flows through the planner node
and verifies all the patterns we've discussed.
"""

import asyncio
import sys
sys.path.insert(0, '/Users/destinkouamba/Projects/Automated-Research-Scientist')

from src.graph.state import ResearchState
from src.agents.nodes import planner_node


async def test_1_successful_planning():
    """Test: Happy path - planner generates valid plan"""
    print("\n" + "="*70)
    print("TEST 1: Successful Planning")
    print("="*70)
    
    # Create initial state
    initial_state: ResearchState = {
        "query": "What are the latest advances in retrieval-augmented generation?",
        "research_context": "Focus on 2024 papers and practical implementations",
        "planner_steps": [],
        "plan_approved": False,
        "research_results": [],
        "synthesis": "",
        "quality_score": 0.0,
        "iteration_count": 0,
        "hallucination_flags": [],
        "final_report": "",
        "processing_log": [],
        "error_message": ""
    }
    
    print(f"\n📥 INPUT STATE:")
    print(f"   Query: {initial_state['query']}")
    print(f"   Context: {initial_state['research_context']}")
    print(f"   Iteration count: {initial_state['iteration_count']}")
    
    # Run planner node
    result = await planner_node(initial_state)
    
    print(f"\n✅ PLANNER OUTPUT:")
    print(f"   Plan approved: {result['plan_approved']}")
    print(f"   Hallucination flags: {result['hallucination_flags']}")
    print(f"   Steps generated: {len(result['planner_steps'])}")
    for i, step in enumerate(result['planner_steps'], 1):
        print(f"      {i}. {step}")
    
    # Simulate LangGraph merging
    merged_state = initial_state.copy()
    merged_state['planner_steps'] = result['planner_steps']  # APPEND semantic
    merged_state['plan_approved'] = result['plan_approved']   # OVERWRITE
    merged_state['hallucination_flags'] = result['hallucination_flags']  # APPEND
    merged_state['processing_log'] = result['processing_log']  # APPEND
    
    print(f"\n🔄 AFTER LANGGRAPH MERGE:")
    print(f"   State now has {len(merged_state['planner_steps'])} planner steps")
    print(f"   Plan approved: {merged_state['plan_approved']}")
    print(f"   Processing log entries: {len(merged_state['processing_log'])}")
    
    assert result['plan_approved'] == True, "Plan should be approved"
    assert len(result['hallucination_flags']) == 0, "No hallucinations expected"
    print("\n✓ TEST PASSED")


async def test_2_invalid_query():
    """Test: Error handling - query too short"""
    print("\n" + "="*70)
    print("TEST 2: Invalid Query (Too Short)")
    print("="*70)
    
    invalid_state: ResearchState = {
        "query": "RAG",  # Too short!
        "research_context": "",
        "planner_steps": [],
        "plan_approved": False,
        "research_results": [],
        "synthesis": "",
        "quality_score": 0.0,
        "iteration_count": 0,
        "hallucination_flags": [],
        "final_report": "",
        "processing_log": [],
        "error_message": ""
    }
    
    print(f"\n📥 INPUT STATE:")
    print(f"   Query: '{invalid_state['query']}' (length: {len(invalid_state['query'])})")
    
    result = await planner_node(invalid_state)
    
    print(f"\n❌ PLANNER OUTPUT (Graceful Failure):")
    print(f"   Error message: {result['error_message']}")
    print(f"   Plan approved: {result['plan_approved']}")
    print(f"   Log entry status: {result['processing_log'][0]['status']}")
    
    assert result['plan_approved'] == False, "Plan should be rejected"
    assert result['error_message'], "Error message should be provided"
    print("\n✓ TEST PASSED")


async def test_3_state_immutability():
    """Test: Verify node doesn't mutate input state"""
    print("\n" + "="*70)
    print("TEST 3: State Immutability")
    print("="*70)
    
    original_state: ResearchState = {
        "query": "How does LangGraph handle state merging?",
        "research_context": "",
        "planner_steps": [],
        "plan_approved": False,
        "research_results": [],
        "synthesis": "",
        "quality_score": 0.0,
        "iteration_count": 0,
        "hallucination_flags": [],
        "final_report": "",
        "processing_log": [],
        "error_message": ""
    }
    
    # Make a copy to compare later
    state_before = original_state.copy()
    
    print(f"\n📥 STATE BEFORE:")
    print(f"   planner_steps: {state_before['planner_steps']}")
    print(f"   iteration_count: {state_before['iteration_count']}")
    
    # Run planner
    result = await planner_node(original_state)
    
    print(f"\n🔍 STATE AFTER (should be unchanged):")
    print(f"   planner_steps: {original_state['planner_steps']}")
    print(f"   iteration_count: {original_state['iteration_count']}")
    
    # Verify input was NOT mutated
    assert original_state['planner_steps'] == state_before['planner_steps'], \
        "Input state should not be mutated!"
    assert original_state['iteration_count'] == state_before['iteration_count'], \
        "Input state should not be mutated!"
    
    print(f"\n✓ Input state remained immutable")
    print(f"✓ Output returned in separate dict: {result.keys()}")
    print("\n✓ TEST PASSED")


async def test_4_append_only_semantics():
    """Test: Verify append-only behavior with multiple calls"""
    print("\n" + "="*70)
    print("TEST 4: Append-Only Semantics (Multiple Planner Runs)")
    print("="*70)
    
    state: ResearchState = {
        "query": "How do transformers scale to long contexts?",
        "research_context": "",
        "planner_steps": [],
        "plan_approved": False,
        "research_results": [],
        "synthesis": "",
        "quality_score": 0.0,
        "iteration_count": 0,
        "hallucination_flags": [],
        "final_report": "",
        "processing_log": [],
        "error_message": ""
    }
    
    print(f"\n📥 INITIAL STATE:")
    print(f"   planner_steps: {state['planner_steps']}")
    print(f"   processing_log: {len(state['processing_log'])} entries")
    
    # First run
    print(f"\n🔄 FIRST PLANNER RUN:")
    result1 = await planner_node(state)
    print(f"   Generated {len(result1['planner_steps'])} steps")
    print(f"   First step: {result1['planner_steps'][0]}")
    
    # Simulate merge (append semantics)
    state['planner_steps'].extend(result1['planner_steps'])
    state['processing_log'].extend(result1['processing_log'])
    
    print(f"\n   After merge:")
    print(f"   - Total planner_steps: {len(state['planner_steps'])}")
    print(f"   - Total log entries: {len(state['processing_log'])}")
    
    # Second run (maybe re-planning due to low confidence)
    print(f"\n🔄 SECOND PLANNER RUN (Re-planning):")
    result2 = await planner_node(state)  # Same query, but different approach
    print(f"   Generated {len(result2['planner_steps'])} steps")
    print(f"   First step: {result2['planner_steps'][0]}")
    
    # Merge again (APPEND, not replace)
    state['planner_steps'].extend(result2['planner_steps'])
    state['processing_log'].extend(result2['processing_log'])
    
    print(f"\n   After second merge:")
    print(f"   - Total planner_steps: {len(state['planner_steps'])}")
    print(f"   - Total log entries: {len(state['processing_log'])}")
    
    # Verify audit trail
    assert len(state['planner_steps']) > 0, "Should have steps"
    assert len(state['processing_log']) == 2, "Should have 2 log entries (one per run)"
    
    print(f"\n✅ AUDIT TRAIL PRESERVED:")
    for i, log in enumerate(state['processing_log'], 1):
        print(f"   Entry {i}: {log['action']} at {log['timestamp']} ({log['status']})")
    
    print("\n✓ TEST PASSED")


async def test_5_error_handling_with_retry():
    """Test: Error handling enables retry logic"""
    print("\n" + "="*70)
    print("TEST 5: Error Handling Enables Retry Logic")
    print("="*70)
    
    state: ResearchState = {
        "query": "",  # Empty query - will fail
        "research_context": "",
        "planner_steps": [],
        "plan_approved": False,
        "research_results": [],
        "synthesis": "",
        "quality_score": 0.0,
        "iteration_count": 0,
        "hallucination_flags": [],
        "final_report": "",
        "processing_log": [],
        "error_message": ""
    }
    
    print(f"\n📥 ATTEMPT 1: Empty query")
    result1 = await planner_node(state)
    print(f"   Plan approved: {result1['plan_approved']}")
    print(f"   Error: {result1['error_message']}")
    
    # Retry with valid query (simulating user providing correct input)
    state['query'] = "What are multi-modal RAG systems?"
    state['error_message'] = ""  # Clear error
    
    print(f"\n📥 ATTEMPT 2: Valid query after user correction")
    result2 = await planner_node(state)
    print(f"   Plan approved: {result2['plan_approved']}")
    print(f"   Steps generated: {len(result2['planner_steps'])}")
    
    # Verify error flow led to success
    assert result1['plan_approved'] == False, "First attempt should fail"
    assert result2['plan_approved'] == True, "Second attempt should succeed"
    
    print("\n✓ TEST PASSED: Error handling enables graceful retry")


async def main():
    """Run all tests"""
    print("\n" + "🧪 "*35)
    print("\n   AUTOMATED RESEARCH SCIENTIST - Integration Tests")
    print("   Testing ResearchState + Planner Node")
    print("\n" + "🧪 "*35)
    
    try:
        await test_1_successful_planning()
        await test_2_invalid_query()
        await test_3_state_immutability()
        await test_4_append_only_semantics()
        await test_5_error_handling_with_retry()
        
        print("\n" + "="*70)
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        print("\nKey Takeaways:")
        print("  1. State merging: Append-only fields preserve history")
        print("  2. Error handling: Graceful failures with clear signals")
        print("  3. Immutability: Input state never mutated")
        print("  4. Audit trail: Every action logged for debugging")
        print("  5. Retry logic: Error signals enable intelligent retries")
        print("\n")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
