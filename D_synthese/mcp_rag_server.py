"""Serveur MCP RAG multimodal dédié à l'agent documentaire."""
import json
from mcp.server.fastmcp import FastMCP
from D_synthese.rag_agent import run_rag

mcp = FastMCP(name="mcp-rag-px200", host="0.0.0.0", port=24000)

@mcp.tool()
def rag_multimodal(question: str, image_ref: str | None = None) -> str:
    """Répond aux questions PX-200 en recherchant les manuels et leurs pictogrammes."""
    result = run_rag(question, image_ref)
    return json.dumps(result, ensure_ascii=False)

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
