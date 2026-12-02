"""Outils de recherche et REPL Python prédéfinis."""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_tavily import TavilySearch
from langchain_experimental.tools import PythonREPLTool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
duckduckgo = DuckDuckGoSearchRun()
tavily = TavilySearch(max_results=3) if os.getenv("TAVILY_API_KEY") else None
python_repl = PythonREPLTool()
print("Test local REPL :", python_repl.invoke("sum([1, 2, 3])"))
print("Sécurité : le REPL exécute du code. Ne l'exposez jamais à des entrées non fiables.")
if not os.getenv("OPENAI_API_KEY"):
    print("Ajoutez OPENAI_API_KEY au fichier .env pour tester l'agent.")
else:
    tools = [duckduckgo, python_repl] + ([tavily] if tavily is not None else [])
    agent = create_agent(model=get_llm(), tools=tools, system_prompt="Réponds en français. Recherche les informations récentes.")
    result = agent.invoke({"messages": [{"role": "user", "content": "Résume une actualité récente sur LangChain."}]})
    print(result["messages"][-1].content)
