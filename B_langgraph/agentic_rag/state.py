"""État partagé par les nœuds du graphe RAG."""
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

class AgentState(TypedDict):
    """Messages, passages récupérés et compteur de réécritures."""
    messages: Annotated[list[AnyMessage], add_messages]
    documents: list[str]
    grade: str
    rewrite_count: int
    query: str
