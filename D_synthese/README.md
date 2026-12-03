# Partie D — Service après-vente PX-200

## Architecture

```mermaid
flowchart LR
  START --> O[orchestrateur]
  O -->|documentation| D[agent_documentaire]
  O -->|garantie| G[agent_garantie]
  O -->|réponse finale| END
  D <--> TD[ToolNode MCP : rag_multimodal]
  G <--> TG[ToolNode local : consulter_garantie]
  D --> O
  G --> O
```

Le graphe LangGraph distingue les deux spécialités. Chaque agent spécialisé a sa propre boucle d'outils, puis rend la main à l'orchestrateur. Le serveur RAG écoute sur `:24000`; la garantie est lue en local sans écriture.

## Installation et lancement

À la racine du projet :

```powershell
if (-not (Test-Path .env)) { New-Item .env -ItemType File }
notepad .env  # renseigner OPENAI_API_KEY, OPENAI_BASE_URL, TEXT_MODEL et VISION_MODEL
uv run python D_synthese/ingest.py
# Terminal 1
uv run python -m D_synthese.mcp_rag_server
# Terminal 2
uv run python -m D_synthese.main
# ou
uv run python -m streamlit run D_synthese/streamlit_app.py
```

L'ingestion crée deux manuels de démonstration si `data/manuels/` est vide. Les légendes visuelles décrivent uniquement les couleurs, formes et textes lisibles, sans interpréter l'illustration ; les légendes et les passages texte sont vectorisés avec sentence-transformers. Les réponses RAG s'appuient sur les passages texte et les photos servent uniquement à rechercher le passage correspondant. Après une modification de l'ingestion, supprimer `chroma_db/` à la racine puis relancer `uv run python D_synthese/ingest.py` pour reconstruire l'index. Les appels texte et vision utilisent le fournisseur compatible OpenAI configuré par `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `TEXT_MODEL` et `VISION_MODEL`. Le premier lancement des embeddings peut télécharger le modèle. Le champ image accepte un fichier téléversé et transmet sa référence au serveur MCP. Pour LangGraph Studio, lancer depuis la racine : `uv run --directory D_synthese python -m langgraph_cli dev --config langgraph.json`.

## Scénarios

1. « Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ? » avec `image_ref="img_px200_01"` : documentation, outil RAG MCP et réponse sourcée.
2. « Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042. » : garantie et registre en lecture seule.

Les tests d'orchestration utilisent des outils et des réponses contrôlés pour vérifier les routes sans appeler les fournisseurs externes. Pour des réponses réelles, démarrer le serveur MCP et renseigner les clés.
