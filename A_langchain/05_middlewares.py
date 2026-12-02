"""Middlewares LangChain : hooks inspectés dans les versions installées du projet."""
import os
import sys
from pathlib import Path
from typing import TypedDict
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, dynamic_prompt, wrap_tool_call, before_agent, HumanInTheLoopMiddleware, ModelRequest
from langchain.messages import ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

class UserContext(TypedDict):
    user_name: str

@wrap_model_call
def dynamic_model(request, handler):
    """Choisit un modèle plus puissant au-delà de six messages."""
    model = get_llm(temperature=0.3) if len(request.messages) > 6 else get_llm()
    print("Modèle sélectionné :", model.model_name)
    return handler(request.override(model=model))

@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    """Adapte le prompt au nom transmis dans le contexte et à la longueur du fil."""
    user_name = (request.runtime.context or {}).get("user_name", "utilisateur")
    return f"Tu es un assistant francophone pour {user_name}. Réponds brièvement." if len(request.messages) > 6 else f"Tu es un assistant pédagogique francophone pour {user_name}."

@tool
def fail_demo(value: str) -> str:
    """Outil de démonstration qui échoue intentionnellement."""
    raise RuntimeError("Panne simulée")

@wrap_tool_call
def tool_error_handling(request, handler):
    """Renvoie une réponse outil lisible quand l'outil lève une exception."""
    try:
        return handler(request)
    except Exception as exc:
        return ToolMessage(content=f"Échec de l'outil : {exc}. Réponds avec les informations disponibles.", tool_call_id=request.tool_call["id"])

@before_agent(can_jump_to=["end"])
def guardrails(state, runtime):
    """Bloque une expression interdite ou une adresse courriel avant le modèle."""
    content = " ".join(str(message.content) for message in state["messages"]).casefold()
    if "mot-interdit" in content or "@" in content:
        return {"messages": [{"role": "assistant", "content": "Requête bloquée par le garde-fou."}], "jump_to": "end"}

if os.getenv("OPENAI_API_KEY"):
    agent = create_agent(model=get_llm(), tools=[fail_demo], middleware=[dynamic_model, dynamic_system_prompt, tool_error_handling, guardrails], context_schema=UserContext)
    result = agent.invoke({"messages": [{"role": "user", "content": "Bonjour !"}]}, context={"user_name": "Mohamed"})
    print(result["messages"][-1].content)

    print("\n=== Démo tool_error_handling ===")
    error_result = agent.invoke(
        {"messages": [{"role": "user", "content": "Appelle obligatoirement fail_demo avec value='test', puis explique brièvement l'erreur en français."}]},
        context={"user_name": "Mohamed"},
    )
    print("Réponse de l'agent :", error_result["messages"][-1].content)

    print("\n=== Démo guardrails ===")
    guardrail_result = agent.invoke(
        {"messages": [{"role": "user", "content": "mot-interdit"}]},
        context={"user_name": "Mohamed"},
    )
    print("Résultat du garde-fou :", guardrail_result["messages"][-1].content)
else:
    print("Ajoutez OPENAI_API_KEY au fichier .env pour tester les hooks du modèle.")

@tool
def sensitive_action(message: str) -> str:
    """Action externe simulée qui exige l'approbation d'un humain."""
    return f"Action approuvée : {message}"

if os.getenv("OPENAI_API_KEY"):
    review_agent = create_agent(model=get_llm(), tools=[sensitive_action], middleware=[HumanInTheLoopMiddleware(interrupt_on={"sensitive_action": True})], checkpointer=InMemorySaver())
    review_config = {"configurable": {"thread_id": "approbation-demo"}}
    paused = review_agent.invoke({"messages": [{"role": "user", "content": "Envoie le message : bonjour"}]}, review_config, version="v2")
    print("Interruptions à valider :", paused.interrupts)
    if paused.interrupts:
        resumed = review_agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), review_config, version="v2")
        print("Après approbation :", resumed.value["messages"][-1].content)
else:
    print("HITL configuré avec checkpointer. Avec OPENAI_API_KEY, l'exemple s'interrompt puis reprend avec Command(resume=...).")
