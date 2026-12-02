"""Lance les deux scénarios de démonstration et affiche une trace des nœuds."""
import asyncio
import os
import sys
import uuid
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from .orchestrator import create_graph

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

async def run_scenario(graph, question: str, image_ref: str | None, label: str) -> None:
    """Diffuse les mises à jour pour rendre visible le parcours dans le graphe."""
    print(f"\nScénario : {label}\nQuestion : {question}")
    trace = []
    answer = None
    final_state = None
    initial = {"messages": [HumanMessage(content=question)], "image_ref": image_ref, "categorie": None, "next": "", "final_answer": None, "steps": 0, "agents_called": [], "tool_calls": [], "sources": []}
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    async for update in graph.astream(initial, config, stream_mode="updates"):
        for node_name, values in update.items():
            trace.append(node_name)
            if values.get("final_answer"):
                answer = values["final_answer"]
                final_state = values
            if values.get("tool_calls"):
                print("Outils :", ", ".join(values["tool_calls"]))
    print("Trace :", " -> ".join(trace), "-> END")
    final_state = (await graph.aget_state(config)).values
    answer = final_state.get("final_answer") or answer
    if answer:
        print("Catégorie :", final_state.get("categorie"), "\nRéponse :", answer)
        if final_state.get("sources"):
            print("Sources :", final_state["sources"])

async def main() -> None:
    """Exécute deux cas après le lancement du serveur MCP RAG."""
    if not os.getenv("OPENAI_API_KEY"):
        print("Ajoutez OPENAI_API_KEY au fichier .env avant l'appel aux LLM.")
        return
    try:
        graph = await create_graph(checkpointer=InMemorySaver())
    except Exception as exc:
        print(f"Impossible de préparer le graphe : {exc}")
        return
    await run_scenario(graph, "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?", "img_px200_01", "documentation et pictogramme")
    await run_scenario(graph, "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.", None, "garantie")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
