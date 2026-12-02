"""Graphe d'orchestration après-vente avec agents et boucles ReAct asynchrones."""
import os
import sys
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_mcp_adapters.client import MultiServerMCPClient
from .agents import make_agent_node, make_tool_node
from .state import ServiceState
from .tools_garantie import consulter_garantie
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

class RouteDecision(BaseModel):
    """Choix structuré de l'orchestrateur."""
    next: Literal["agent_documentaire", "agent_garantie", "FINISH"] = Field(description="Agent spécialisé unique ou fin de traitement")
    raison: str = Field(description="Motif bref du routage")

async def create_graph(
    doc_tools: list | None = None,
    route_decider=None,
    test_nodes: dict | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Construit le graphe; en production, charge le tool RAG depuis MCP streamable HTTP."""
    if doc_tools is None:
        client = MultiServerMCPClient({"mcp_rag": {"transport": "streamable_http", "url": "http://localhost:24000/mcp"}})
        try:
            doc_tools = await client.get_tools()
        except Exception as exc:
            raise RuntimeError(f"Serveur MCP RAG injoignable sur le port 24000 : {exc}") from exc
    rag_tools = [tool for tool in doc_tools if tool.name == "rag_multimodal"]
    if not rag_tools:
        raise RuntimeError("Le serveur MCP ne publie pas le tool rag_multimodal.")
    warranty_tools = [consulter_garantie]
    test_nodes = test_nodes or {}

    async def orchestrator(state: ServiceState):
        """Route une demande, termine après une réponse d'agent et limite les passes."""
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        step_count = state.get("steps", 0) + 1
        if state.get("final_answer") or (isinstance(last, AIMessage) and last.name in {"agent_documentaire", "agent_garantie"} and not last.tool_calls):
            answer = state.get("final_answer") or str(last.content)
            return {"final_answer": answer, "next": "FINISH", "steps": step_count}
        if step_count > 4:
            answer = "La demande n'a pas pu être traitée après plusieurs étapes. Reformulez la question ou contactez le support."
            return {"final_answer": answer, "next": "FINISH", "steps": step_count}
        if not os.getenv("OPENAI_API_KEY") and route_decider is None:
            raise RuntimeError("OPENAI_API_KEY est absente du fichier .env.")
        if route_decider:
            decision = await route_decider(state)
        else:
            prompt = SystemMessage(content="Classe la demande dans une seule catégorie. Documentation : fonctionnement, voyant, pictogramme, dépannage, manuel ou photo. Garantie : statut de garantie et numéro de série. N'appelle jamais les deux agents. Si l'historique contient déjà une réponse spécialisée, choisis FINISH.")
            decision = await get_llm().with_structured_output(RouteDecision).ainvoke([prompt, *messages])
        selected = decision.next
        if selected == "FINISH":
            answer = "Je n'ai pas pu déterminer la catégorie de la demande. Précisez le problème documentaire ou le numéro de série."
            return {"final_answer": answer, "next": "FINISH", "steps": step_count}
        called = list(state.get("agents_called", []))
        if selected in called:
            answer = "Cette demande a déjà été transmise à l'agent concerné. La limite de traitement a été atteinte."
            return {"final_answer": answer, "next": "FINISH", "steps": step_count}
        called.append(selected)
        category = "documentation" if selected == "agent_documentaire" else "garantie"
        return {"next": selected, "categorie": category, "steps": step_count, "agents_called": called}

    doc_prompt = "Tu es l'agent documentaire PX-200. Tu disposes uniquement de rag_multimodal. Appelle-le pour chaque demande technique et passe la référence d'image si elle existe. Réponds avec les sources retournées."
    warranty_prompt = "Tu es l'agent garantie PX-200. Tu disposes uniquement de consulter_garantie. Extrais le numéro de série, appelle l'outil et explique le statut, les dates et les données fournies. N'invente aucune garantie."
    doc_agent = test_nodes.get("agent_documentaire") or make_agent_node("agent_documentaire", rag_tools, doc_prompt)
    warranty_agent = test_nodes.get("agent_garantie") or make_agent_node("agent_garantie", warranty_tools, warranty_prompt)
    doc_tools_node = make_tool_node(rag_tools, "documentation")
    warranty_tools_node = make_tool_node(warranty_tools, "garantie")

    def route_orchestrator(state: ServiceState) -> str:
        """Suit le prochain agent spécialisé ou termine l'exécution."""
        return state.get("next", "FINISH")

    def route_documentary(state: ServiceState) -> str:
        """Boucle vers ses outils, sinon rend la main à l'orchestrateur."""
        return "tools" if state["messages"][-1].tool_calls else "orchestrator"

    def route_warranty(state: ServiceState) -> str:
        """Boucle vers son outil local, sinon rend la main à l'orchestrateur."""
        return "tools" if state["messages"][-1].tool_calls else "orchestrator"

    builder = StateGraph(ServiceState)
    builder.add_node("orchestrator", orchestrator)
    builder.add_node("agent_documentaire", doc_agent)
    builder.add_node("doc_tools", doc_tools_node)
    builder.add_node("agent_garantie", warranty_agent)
    builder.add_node("warranty_tools", warranty_tools_node)
    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges("orchestrator", route_orchestrator, {"agent_documentaire": "agent_documentaire", "agent_garantie": "agent_garantie", "FINISH": END})
    builder.add_conditional_edges("agent_documentaire", route_documentary, {"tools": "doc_tools", "orchestrator": "orchestrator"})
    builder.add_edge("doc_tools", "agent_documentaire")
    builder.add_conditional_edges("agent_garantie", route_warranty, {"tools": "warranty_tools", "orchestrator": "orchestrator"})
    builder.add_edge("warranty_tools", "agent_garantie")
    return builder.compile(checkpointer=checkpointer)
