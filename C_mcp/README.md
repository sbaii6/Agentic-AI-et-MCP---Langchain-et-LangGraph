# Partie C — MCP

Les outils MCP s'exécutent sur le serveur FastMCP ; les clients utilisent le transport HTTP streamable et restent asynchrones.

```powershell
# Terminal 1
uv run python C_mcp/mcp_server.py
# Terminal 2
uv run python C_mcp/agent_langchain_client.py
# Inspection indépendante
npx @modelcontextprotocol/inspector
# Client LangGraph
uv run jupyter lab C_mcp/agent_langgraph_client.ipynb
```

Dans l'Inspector, sélectionner **Streamable HTTP** et `http://localhost:23000/mcp`. `web_search` nécessite `TAVILY_API_KEY`. Les étapes n8n et le workflow exporté sont dans `n8n/`.
