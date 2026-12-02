"""Petit RAG agentique sur des PDF déposés dans A_langchain/data/."""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from llm_factory import get_embeddings, get_llm

load_dotenv(project_root / ".env")
pdf_dir = Path(__file__).parent / "data"
pdf_dir.mkdir(exist_ok=True)
pdf_files = list(pdf_dir.glob("*.pdf"))

if not os.getenv("OPENAI_API_KEY"):
    print("Ajoutez OPENAI_API_KEY au .env et des PDF dans A_langchain/data/.")
elif not pdf_files:
    print("Aucun PDF : déposez un fichier dans A_langchain/data/.")
else:
    documents = []
    for pdf_path in pdf_files:
        pages = PyMuPDFLoader(str(pdf_path)).load()
        for page in pages:
            page.metadata["doc"] = pdf_path.name
        documents.extend(pages)
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(documents)
    vector_store = Chroma.from_documents(chunks, get_embeddings(), persist_directory=str(Path(__file__).parent / "chroma_db"))
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    @tool
    def search_documents(query: str) -> str:
        """Recherche des extraits de PDF indexés et retourne le texte avec document et page."""
        results = retriever.invoke(query)
        return "\n\n".join(f"[{item.metadata.get('doc', 'document')}, page {item.metadata.get('page', 0) + 1}] {item.page_content}" for item in results)

    agent = create_agent(model=get_llm(), tools=[search_documents], system_prompt="Réponds en français à partir des documents et cite [document, page X]. Signale les informations absentes.", checkpointer=InMemorySaver())
    result = agent.invoke({"messages": [{"role": "user", "content": "Résume le document en citant les sources."}]}, {"configurable": {"thread_id": "rag-demo"}})
    print(result["messages"][-1].content)
