"""Tests asynchrones des deux routes avec des outils sans dépendance externe."""
import json
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from D_synthese.orchestrator import RouteDecision, create_graph
from D_synthese import agents

def make_tools(calls: list[str]):
    """Crée des outils déterministes et enregistre chaque exécution."""
    @tool
    def rag_multimodal(question: str, image_ref: str | None = None) -> str:
        """Recherche de démonstration dans le manuel PX-200."""
        calls.append("rag_multimodal")
        return json.dumps({"answer": "Le voyant orange clignotant signifie bourrage papier.", "sources": [{"doc": "PX200_guide_utilisation.pdf", "page": 1, "type": "image", "ref": "I1"}]})
    return rag_multimodal

def make_test_nodes(agent_calls: dict[str, int]):
    """Simule une boucle ReAct : tool call, observation, réponse finale."""
    async def doc_agent(state):
        agent_calls["agent_documentaire"] += 1
        if not any(isinstance(message, ToolMessage) for message in state["messages"]):
            return {"messages": [AIMessage(content="", name="agent_documentaire", tool_calls=[{"name": "rag_multimodal", "args": {"question": "voyant orange clignotant PX-200", "image_ref": state.get("image_ref")}, "id": "doc-call-1", "type": "tool_call"}])]}
        return {"messages": [AIMessage(content="Le voyant orange clignotant indique un bourrage papier [PX200_guide_utilisation.pdf, p. 2].", name="agent_documentaire")]}

    async def warranty_agent(state):
        agent_calls["agent_garantie"] += 1
        if not any(isinstance(message, ToolMessage) for message in state["messages"]):
            return {"messages": [AIMessage(content="", name="agent_garantie", tool_calls=[{"name": "consulter_garantie", "args": {"numero_serie": "PX200-0042"}, "id": "warranty-call-1", "type": "tool_call"}])]}
        return {"messages": [AIMessage(content="Le PX200-0042 est sous garantie jusqu'au 2027-02-14.", name="agent_garantie")]}
    return {"agent_documentaire": doc_agent, "agent_garantie": warranty_agent}

@pytest.mark.asyncio
async def test_documentation_scenario_calls_remote_tool_once_and_finishes():
    """Vérifie catégorie documentation, outil MCP, source et fin du graphe."""
    tool_calls = []
    agent_calls = {"agent_documentaire": 0, "agent_garantie": 0}
    async def route(state):
        return RouteDecision(next="agent_documentaire", raison="Pictogramme à identifier")
    graph = await create_graph(doc_tools=[make_tools(tool_calls)], route_decider=route, test_nodes=make_test_nodes(agent_calls), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "scenario-doc"}}
    result = await graph.ainvoke({"messages": [HumanMessage(content="Que signifie le pictogramme ?")], "image_ref": "img_px200_01", "categorie": None, "next": "", "final_answer": None, "steps": 0, "agents_called": [], "tool_calls": [], "sources": []}, config)
    snapshot = await graph.aget_state(config)
    assert result["categorie"] == "documentation"
    assert result["agents_called"] == ["agent_documentaire"]
    assert result["tool_calls"] == ["rag_multimodal"] and tool_calls == ["rag_multimodal"]
    assert result["sources"][0]["page"] == 1
    assert result["next"] == "FINISH" and snapshot.next == ()
    assert agent_calls == {"agent_documentaire": 2, "agent_garantie": 0}

@pytest.mark.asyncio
async def test_warranty_scenario_calls_only_local_tool_and_finishes():
    """Vérifie catégorie garantie, outil local, agent unique et terminaison."""
    agent_calls = {"agent_documentaire": 0, "agent_garantie": 0}
    @tool
    def rag_multimodal(question: str, image_ref: str | None = None) -> str:
        """Outil de remplacement non attendu dans le scénario garantie."""
        raise AssertionError("L'outil documentaire ne doit pas être appelé.")
    async def route(state):
        return RouteDecision(next="agent_garantie", raison="Le message contient un numéro de série")
    graph = await create_graph(doc_tools=[rag_multimodal], route_decider=route, test_nodes=make_test_nodes(agent_calls), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "scenario-garantie"}}
    result = await graph.ainvoke({"messages": [HumanMessage(content="PX200-0042 est-il couvert ?")], "image_ref": None, "categorie": None, "next": "", "final_answer": None, "steps": 0, "agents_called": [], "tool_calls": [], "sources": []}, config)
    snapshot = await graph.aget_state(config)
    assert result["categorie"] == "garantie"
    assert result["agents_called"] == ["agent_garantie"]
    assert result["tool_calls"] == ["consulter_garantie"]
    assert "sous garantie" in result["messages"][-1].content
    assert result["next"] == "FINISH" and snapshot.next == ()
    assert agent_calls == {"agent_documentaire": 0, "agent_garantie": 2}

@pytest.mark.asyncio
async def test_graph_defaults_to_platform_managed_persistence():
    """Vérifie que Studio peut charger le graphe sans checkpointer personnalisé."""
    graph = await create_graph(doc_tools=[make_tools([])])
    assert graph.checkpointer is None

@pytest.mark.asyncio
async def test_document_agent_prompt_includes_image_guidance(monkeypatch):
    """Vérifie les consignes de restitution et de description visuelle."""
    prompts = []

    class FakeModel:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            prompts.append(messages[0].content)
            return AIMessage(content="Réponse de test")

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agents, "get_llm", lambda: FakeModel())
    node = agents.make_agent_node("agent_documentaire", [], "Prompt de base.")

    await node({"messages": [], "image_ref": "photo.png"})

    prompt = prompts[0]
    assert "Recopie en tête de ta réponse la ligne « Image analysée : ... »" in prompt
    assert "relie-le explicitement au tableau des voyants du manuel (couleur et état)" in prompt
    assert "N'affirme jamais qu'un élément clignote si l'image ne le montre pas." in prompt
