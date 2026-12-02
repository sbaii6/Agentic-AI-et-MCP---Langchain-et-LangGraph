# TP5 — Agentic AI, LangChain, LangGraph et MCP

Projet pédagogique organisé en quatre parties indépendantes. Les notebooks et exemples sont rédigés en français et utilisent les API LangChain 1.x.

## Installation et configuration

Prérequis : Python 3.13 ou supérieur et [uv](https://docs.astral.sh/uv/).

```powershell
if (-not (Test-Path .env)) { New-Item .env -ItemType File }
notepad .env
uv sync
```

Renseigner dans `.env` les variables nécessaires : `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `TEXT_MODEL`, `VISION_MODEL` et `TAVILY_API_KEY`. Choisir un modèle de vision qui prend en charge les images. Ne jamais publier `.env`.

Dans VS Code ou Jupyter, sélectionner le noyau `.venv`. Le fichier `.env` est ignoré par Git et doit être créé localement.

## Parties

- `A_langchain/` : agents, mémoire, outils, middlewares et RAG.
- `B_langgraph/` : principes de graphe et agentic RAG.
- `C_mcp/` : serveur et clients MCP, intégration n8n.
- `D_synthese/` : service après-vente documentaire et garantie.

Chaque partie a son propre README et ses commandes. Les appels aux modèles nécessitent la clé du fournisseur compatible configuré ; les recherches Web nécessitent aussi une clé Tavily.

## Commandes de démonstration

Lancer les serveurs dans des terminaux séparés avant leurs clients.

```powershell
# MCP Inspector : terminal 1
uv run python C_mcp/mcp_server.py
# MCP Inspector : terminal 2
npx @modelcontextprotocol/inspector

# Agent MCP interactif
uv run python C_mcp/agent_langchain_client.py

# Service PX-200 : indexation puis serveur MCP RAG
uv run python D_synthese/ingest.py
uv run python -m D_synthese.mcp_rag_server
# Scénarios en terminal séparé
uv run python -m D_synthese.main
# Interface Streamlit PX-200
uv run python -m streamlit run D_synthese/streamlit_app.py
# LangGraph Studio PX-200
uv run --directory D_synthese python -m langgraph_cli dev --config langgraph.json

# n8n local (si le conteneur n8n n'est pas déjà lancé)
docker run --rm -it --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

Importer `C_mcp/n8n/My workflow.json` dans n8n et configurer les identifiants Groq. Le MCP Client Tool utilise `http://host.docker.internal:23000/mcp`.

## Captures

Enregistrer les six captures demandées dans `captures/` :

- `01_mcp_inspector.png`
- `02_agent_mcp.png`
- `03_n8n.png`
- `04_main_py.png`
- `05_streamlit.png`
- `06_langgraph_studio.png`

Après la démonstration, révoquer puis régénérer les clés Groq et Tavily, et mettre les nouvelles valeurs uniquement dans `.env`.
