"""Agent simple LangChain 1.x : exécuter avec `uv run python A_langchain/01_simple_agent.py`."""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
if not os.getenv("OPENAI_API_KEY"):
    print("Ajoutez OPENAI_API_KEY au fichier .env.")
else:
    agent = create_agent(model=get_llm(), tools=[], system_prompt="Tu es un assistant pédagogique. Réponds en français.")
    result = agent.invoke({"messages": [{"role": "user", "content": "Explique en une phrase ce qu’est un agent IA."}]})
    print(result["messages"][-1].content)
