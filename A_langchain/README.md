# Partie A — LangChain

Depuis la racine du projet, créer `.env` s'il n'existe pas déjà, puis renseigner localement les variables `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `TEXT_MODEL`, `VISION_MODEL` et `TAVILY_API_KEY`. Ne jamais publier `.env`. Enregistrer le noyau et lancer JupyterLab :

```powershell
if (-not (Test-Path .env)) { New-Item .env -ItemType File }
notepad .env
uv run python -m ipykernel install --sys-prefix --name tp5-agentic-ai --display-name "Python 3.13 (tp5-agentic-ai)"
uv run jupyter lab
```

Ouvrir les six notebooks dans l'ordre. Les fichiers `.py` associés peuvent aussi être lancés individuellement (`uv run python A_langchain/01_simple_agent.py`, etc.). Sans clé, ils affichent une indication au lieu d'appeler le fournisseur. Les outils RH et météo sont des données fictives pour l'exercice.
