"""LangGraph-based query routing workflow for policy Q&A."""
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END

from app.models.schemas import PolicyQuery, PolicyAnswer
from app.services.query_service import get_query_service


class PolicyWorkflowState(TypedDict):
    """Shared state across the LangGraph workflow."""
    query: PolicyQuery
    answer: Optional[PolicyAnswer]
    error: Optional[str]


async def process_query_node(state: PolicyWorkflowState) -> dict:
    """Node: Classify query and route to appropriate handler."""
    try:
        service = get_query_service()
        answer = await service.process_query(state["query"])
        return {"answer": answer, "error": None}
    except Exception as e:
        return {"error": f"Query processing failed: {str(e)}"}


# Build the graph
workflow = StateGraph(PolicyWorkflowState)
workflow.add_node("process_query", process_query_node)
workflow.set_entry_point("process_query")
workflow.add_edge("process_query", END)

# Compile
policy_agent = workflow.compile()
