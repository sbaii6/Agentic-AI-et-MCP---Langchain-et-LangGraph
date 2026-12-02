"""Serveur MCP FastMCP avec deux outils accessibles en HTTP streamable."""
from pathlib import Path
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from langchain_tavily import TavilySearch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
mcp = FastMCP(name="mcp-server", host="0.0.0.0", port=23000)

@mcp.tool()
def get_employee_infos(name: str) -> dict:
    """Retourne les données RH de démonstration d'un employé."""
    if name.casefold() == "mohamed":
        return {"name": "Mohamed", "salary": 21000, "seniority": 12}
    return {"error": f"Employé inconnu : {name}"}

@mcp.tool()
def web_search(query: str) -> str:
    """Recherche une information récente sur le Web avec Tavily."""
    try:
        return str(TavilySearch(max_results=5).invoke({"query": query}))
    except Exception as exc:
        return f"La recherche Web a échoué : {exc}. Vérifiez TAVILY_API_KEY."

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
