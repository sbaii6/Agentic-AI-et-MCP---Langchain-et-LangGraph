"""Nœuds d'agentic RAG : décision, récupération, évaluation et génération."""
import os
import sys
from pathlib import Path
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm_factory import get_llm
try:
    from .state import AgentState
    from .tools import get_retriever
except ImportError:
    from state import AgentState
    from tools import get_retriever

@tool
def retrieve_documents(query: str) -> str:
    """Recherche dans les PDF du cours et renvoie les extraits avec leurs pages."""
    retriever = get_retriever()
    if retriever is None:
        return "Aucun index trouvé. Déposez des PDF dans A_langchain/data puis exécutez le notebook RAG de la partie A."
    docs = retriever.invoke(query)
    return "\n\n".join(f"[{doc.metadata.get('source', 'document')}, page {doc.metadata.get('page', 0) + 1}] {doc.page_content}" for doc in docs)

class RelevanceGrade(BaseModel):
    """Décision structurée sur la pertinence des passages."""
    binary_score: str = Field(description="yes si le contexte aide à répondre, sinon no")

def generate_query_or_respond(state: AgentState):
    """Demande au modèle de répondre ou d'appeler le retriever."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY est absente du fichier .env.")
    model = get_llm().bind_tools([retrieve_documents])
    system = "Tu es un assistant documentaire. Pour une question liée aux documents, appelle retrieve_documents avec une requête courte. Sinon réponds directement."
    query = state.get("query", "")
    query_message = [HumanMessage(content=f"Requête de recherche : {query}")] if query else []
    response = model.invoke([SystemMessage(content=system), *state["messages"], *query_message])
    return {"messages": [response]}

def route_after_decision(state: AgentState) -> str:
    """Envoie vers retrieve seulement si le modèle a demandé l'outil."""
    last = state["messages"][-1]
    return "retrieve" if isinstance(last, AIMessage) and last.tool_calls else "end"

def retrieve(state: AgentState):
    """Exécute l'appel d'outil du modèle et stocke les passages."""
    message = state["messages"][-1]
    call = message.tool_calls[0]
    output = retrieve_documents.invoke(call["args"])
    tool_message = ToolMessage(content=output, tool_call_id=call["id"])
    return {"messages": [tool_message], "documents": []}

def grade_documents(state: AgentState):
    """Évalue la pertinence des passages avec une sortie Pydantic yes/no."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY est absente du fichier .env.")
    context = "\n".join(str(message.content) for message in state["messages"] if isinstance(message, ToolMessage))
    question = next((str(message.content) for message in reversed(state["messages"]) if isinstance(message, HumanMessage)), "")
    grader = get_llm().with_structured_output(RelevanceGrade)
    grade = grader.invoke(f"Question : {question}\nContexte : {context}\nLe contexte est-il utile ? Réponds yes ou no.")
    return {"documents": [context], "grade": grade.binary_score, "rewrite_count": state.get("rewrite_count", 0)}

def route_after_grade(state: AgentState) -> str:
    """Réécrit au plus deux fois si les passages sont hors sujet."""
    if state.get("grade") == "yes":
        return "generate_answer"
    return "rewrite_question" if state.get("rewrite_count", 0) < 2 else "generate_answer"

def rewrite_question(state: AgentState):
    """Reformule la dernière question en requête de recherche plus utile."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY est absente du fichier .env.")
    question = next((str(message.content) for message in reversed(state["messages"]) if isinstance(message, HumanMessage)), "")
    response = get_llm().invoke(f"Reformule cette question en requête de recherche documentaire concise : {question}")
    return {"query": str(response.content), "rewrite_count": state.get("rewrite_count", 0) + 1}

def generate_answer(state: AgentState):
    """Rédige une réponse française avec les références récupérées."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY est absente du fichier .env.")
    question = next((str(message.content) for message in reversed(state["messages"]) if isinstance(message, HumanMessage)), "")
    context = "\n".join(str(message.content) for message in state["messages"] if isinstance(message, ToolMessage))
    response = get_llm().invoke(f"Réponds en français uniquement à partir des extraits. Cite [document, page X]. Dis si l'information est absente.\nQuestion : {question}\nExtraits :\n{context}")
    return {"messages": [response]}
