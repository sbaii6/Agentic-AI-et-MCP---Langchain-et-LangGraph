# Partie B — LangGraph

Lancer les exemples depuis la racine du projet après `uv sync` et la configuration de `.env`.

```powershell
uv run jupyter lab B_langgraph/01_basics.ipynb
uv run --directory B_langgraph/agentic_rag python -m langgraph_cli dev --config langgraph.json
uv run python -m streamlit run B_langgraph/agentic_rag/streamlit_app.py
```

Le graphe RAG lit l'index Chroma généré par le notebook A6 dans `A_langchain/chroma_db/` à partir des PDF de `A_langchain/data/`.
