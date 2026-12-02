"""État du graphe d'orchestration après-vente."""
from typing import Annotated, Literal, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

class ServiceState(TypedDict):
    """Messages, catégorie, référence image et garde-fous du flot."""
    messages: Annotated[list[AnyMessage], add_messages]
    image_ref: str | None
    categorie: Literal["documentation", "garantie"] | None
    next: str
    final_answer: str | None
    steps: int
    agents_called: list[str]
    tool_calls: list[str]
    sources: list[dict]
