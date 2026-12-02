"""Client LangChain asynchrone pour le serveur MCP de démonstration."""
import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJECT_ROOT))
from llm_factory import get_llm

load_dotenv(PROJECT_ROOT / ".env", override=True)


async def main() -> None:
    """Charge les outils MCP et ouvre une boucle de dialogue asynchrone."""
    if not os.getenv("OPENAI_API_KEY"):
        print("Ajoutez OPENAI_API_KEY au fichier .env.")
        return

    client = MultiServerMCPClient(
        {"mcp_server": {"transport": "streamable_http", "url": "http://localhost:23000/mcp"}}
    )
    try:
        tools = await client.get_tools()
    except Exception as exc:
        print(f"Serveur MCP injoignable ({exc}). Lancez d'abord uv run C_mcp/mcp_server.py.")
        return

    agent = create_agent(
        model=get_llm(),
        tools=tools,
        system_prompt="Réponds en français. Utilise les outils MCP pour les données RH ou les recherches Web.",
    )
    print("Agent MCP prêt. Tapez exit pour quitter.")
    while True:
        question = await asyncio.to_thread(input, "Vous : ")
        if question.strip().casefold() == "exit":
            break
        try:
            result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
            print("Agent :", result["messages"][-1].content)
        except Exception as exc:
            print(f"Échec de l'appel à l'agent : {exc}")


if __name__ == "__main__":
    asyncio.run(main())