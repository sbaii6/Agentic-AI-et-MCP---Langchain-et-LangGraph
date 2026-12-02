"""Graphe élémentaire avec deux outils, routage conditionnel et mémoire."""
import os
import sys
from typing import Annotated, TypedDict
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

class AgentState(TypedDict):
    """État des messages avec fusion gérée par add_messages."""
    messages: Annotated[list[AnyMessage], add_messages]

@tool
def multiply(a: float, b: float) -> float:
    """Multiplie deux nombres et renvoie leur produit."""
    return a * b

@tool
def divide(a: float, b: float) -> float:
    """Divise a par b ; refuse un diviseur égal à zéro."""
    if b == 0:
        raise ValueError("La division par zéro est impossible.")
    return a / b

tools = [multiply, divide]

def assistant(state: AgentState):
    """Appelle le modèle avec les outils disponibles."""
    model = get_llm().bind_tools(tools)
    return {"messages": [model.invoke(state["messages"])]}

def should_continue(state: AgentState) -> str:
    """Route les appels d'outil vers tools, sinon termine le graphe."""
    last_message = state["messages"][-1]
    return "continue" if last_message.tool_calls else "end"

builder = StateGraph(AgentState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", should_continue, {"continue": "tools", "end": END})
builder.add_edge("tools", "assistant")
memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

try:
    graph_png = graph.get_graph().draw_mermaid_png()
    Path(__file__).with_name("graph_basics.png").write_bytes(graph_png)
    print("Graphe exporté dans B_langgraph/graph_basics.png")
except Exception as exc:
    print("Export PNG indisponible ; Mermaid :\n", graph.get_graph().draw_mermaid(), "\nDétail :", exc)

if os.getenv("OPENAI_API_KEY"):
    config = {"configurable": {"thread_id": "basics-1"}}
    result = graph.invoke({"messages": [HumanMessage(content="Add 6 to 7 then divide by 2 and multiply by 5. Puis donne moi un proverbe.")]}, config)
    print(result["messages"][-1].content)
    print("Messages mémorisés :", len(graph.get_state(config).values["messages"]))
else:
    print("Graphe compilé avec ToolNode et InMemorySaver. Ajoutez OPENAI_API_KEY pour lancer la conversation de calcul.")
