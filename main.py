import asyncio
from dotenv import load_dotenv
from src.graph.builder import build_research_graph

load_dotenv()


async def run(query: str):
    graph = build_research_graph()
    initial_state = {
        "query": query,
        "research_context": "",
        "planner_steps": [],
        "research_results": [],
        "processing_log": [],
        "iteration_count": 0,
        "quality_score": 0.0,
        "plan_approved": False,
        "final_report": "",
        "error_message": "",
    }

    print(f"\nResearching: {query}\n{'─' * 60}")
    final_state = await graph.ainvoke(initial_state)

    print(f"\nQuality score: {final_state['quality_score']}")
    print(f"Sources fetched: {len(final_state['research_results'])} steps\n")

    for i, result in enumerate(final_state["research_results"], 1):
        print(f"--- Step {i} ---")
        print(result[:600])
        print()

    if final_state.get("final_report"):
        print("=" * 60)
        print("FINAL REPORT")
        print("=" * 60)
        print(final_state["final_report"])

    if final_state.get("error_message"):
        print(f"\nError: {final_state['error_message']}")


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What are the latest advances in quantum computing?"
    asyncio.run(run(query))
