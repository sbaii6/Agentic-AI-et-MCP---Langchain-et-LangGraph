"""Accès au retriever Chroma pour le graphe LangGraph."""
from pathlib import Path
import sys
from dotenv import load_dotenv
from langchain_chroma import Chroma

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from llm_factory import get_embeddings

load_dotenv(PROJECT_ROOT / ".env")
PDF_DIR = PROJECT_ROOT / "A_langchain" / "data"
DB_DIR = PROJECT_ROOT / "A_langchain" / "chroma_db"

def get_retriever():
    """Charge le retriever si un index a déjà été créé."""
    if not DB_DIR.exists():
        return None
    store = Chroma(persist_directory=str(DB_DIR), embedding_function=get_embeddings())
    return store.as_retriever(search_kwargs={"k": 4})
