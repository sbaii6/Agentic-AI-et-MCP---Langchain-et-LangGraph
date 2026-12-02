"""Exemple LangGraph asynchrone utilisant les outils d'un serveur MCP distant."""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from typing import Annotated, TypedDict
from langchain_mcp_adapters.client import MultiServerMCPClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from llm_factory import get_llm

load_dotenv(PROJECT_ROOT / ".env")

class AgentState(TypedDict):
    """État du mini graphe MCP."""
    messages: Annotated[list[AnyMessage], add_messages]

async def build_graph():
    """Construit le graphe après découverte asynchrone des outils distants."""
    client = MultiServerMCPClient({"mcp_server": {"transport": "streamable_http", "url": "http://localhost:23000/mcp"}})
    tools = await client.get_tools()
    model = get_llm().bind_tools(tools)

    async def assistant(state: AgentState):
        """Fait le prochain tour du modèle avec les outils MCP."""
        return {"messages": [await model.ainvoke(state["messages"])]}

    def route(state: AgentState) -> str:
        """Continue vers les outils si le modèle a émis un tool_call."""
        return "tools" if state["messages"][-1].tool_calls else "end"

    builder = StateGraph(AgentState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", route, {"tools": "tools", "end": END})
    builder.add_edge("tools", "assistant")
    return builder.compile()

async def main() -> None:
    """Interroge le graphe si les identifiants sont configurés."""
    if not os.getenv("OPENAI_API_KEY"):
        print("Ajoutez OPENAI_API_KEY au fichier .env.")
        return
    try:
        graph = await build_graph()
        result = await graph.ainvoke({"messages": [{"role": "user", "content": "Quel est le salaire de Mohamed ?"}]})
        print(result["messages"][-1].content)
    except Exception as exc:
        print(f"Impossible d'appeler le serveur MCP : {exc}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
