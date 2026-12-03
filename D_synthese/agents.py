"""Agents spécialisés documentaires et garantie, chacun avec son LLM et ses outils."""
import os
import sys
from pathlib import Path
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.prebuilt import ToolNode
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

from .state import ServiceState

def make_agent_node(agent_name: str, tools: list, system_prompt: str):
    """Construit le nœud ReAct d'un agent spécialisé."""
    async def agent_node(state: ServiceState):
        """Appelle son propre modèle avec uniquement les outils de sa spécialité."""
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY est absente du fichier .env.")
        model = get_llm().bind_tools(tools)
        prompt = system_prompt
        if agent_name == "agent_documentaire":
            prompt += (
                f" Référence de l'image utilisateur : {state.get('image_ref') or 'aucune'} ; "
                "transmets-la à rag_multimodal si elle est définie. Recopie en tête de ta réponse "
                "la ligne « Image analysée : ... » retournée par rag_multimodal. Si l'image montre "
                "un voyant matériel, relie-le explicitement au tableau des voyants du manuel "
                "(couleur et état). Si l'image montre aussi un élément absent du manuel "
                "(message à l'écran, pictogramme), signale-le séparément. N'affirme jamais qu'un "
                "élément clignote si l'image ne le montre pas."
            )
        message = await model.ainvoke([SystemMessage(content=prompt), *state["messages"]])
        response = AIMessage(content=message.content, tool_calls=message.tool_calls, name=agent_name)
        return {"messages": [response]}
    return agent_node

def make_tool_node(tools: list, label: str):
    """Crée un ToolNode asynchrone et journalise ses appels et ses sources."""
    tool_node = ToolNode(tools, handle_tool_errors=True)
    async def execute(state: ServiceState):
        """Exécute les tool calls en cours, puis conserve les métadonnées utiles à l'UI."""
        result = await tool_node.ainvoke({"messages": state["messages"]})
        messages = result["messages"]
        tool_names = [call["name"] for call in state["messages"][-1].tool_calls]
        sources = list(state.get("sources", []))
        if label == "documentation":
            import json
            for message in messages:
                try:
                    content = message.content
                    if isinstance(content, list):
                        content = "\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
                    payload = json.loads(str(content))
                    sources.extend(payload.get("sources", []))
                except (ValueError, TypeError):
                    continue
        return {"messages": messages, "tool_calls": [*state.get("tool_calls", []), *tool_names], "sources": sources}
    return execute
