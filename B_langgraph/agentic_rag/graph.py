"""Construction du graphe d'agentic RAG LangGraph."""
from langgraph.graph import END, START, StateGraph
try:
    from .state import AgentState
    from .nodes import generate_query_or_respond, retrieve, grade_documents, rewrite_question, generate_answer, route_after_decision, route_after_grade
except ImportError:
    from state import AgentState
    from nodes import generate_query_or_respond, retrieve, grade_documents, rewrite_question, generate_answer, route_after_decision, route_after_grade

def build_graph(checkpointer=None):
    """Assemble le cycle décision-retrieval-évaluation-réponse avec deux réécritures maximum."""
    builder = StateGraph(AgentState)
    builder.add_node("generate_query_or_respond", generate_query_or_respond)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_question", rewrite_question)
    builder.add_node("generate_answer", generate_answer)
    builder.add_edge(START, "generate_query_or_respond")
    builder.add_conditional_edges("generate_query_or_respond", route_after_decision, {"retrieve": "retrieve", "end": END})
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges("grade_documents", route_after_grade, {"generate_answer": "generate_answer", "rewrite_question": "rewrite_question"})
    builder.add_edge("rewrite_question", "generate_query_or_respond")
    builder.add_edge("generate_answer", END)
    return builder.compile(checkpointer=checkpointer)

graph = build_graph()
