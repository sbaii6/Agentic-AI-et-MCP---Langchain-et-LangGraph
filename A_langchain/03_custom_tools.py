"""Outils déclarés avec @tool et descriptions utilisées par le modèle."""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from ddgs.exceptions import DDGSException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
web = DuckDuckGoSearchRun()

@tool
def search(query: str) -> str:
    """Recherche des informations récentes sur le Web pour répondre à une question factuelle."""
    try:
        return web.run(query)
    except DDGSException as exc:
        return f"Recherche Web indisponible : {exc}. Vérifiez la connexion réseau/DNS puis réessayez."

@tool
def get_weather(city: str) -> str:
    """Donne une météo fictive à Marrakech pour illustrer l'appel d'un outil."""
    return "Démonstration : ciel ensoleillé, 24 °C (valeur fictive)." if city.casefold() == "marrakech" else "Ville absente du jeu de démonstration."

@tool
def get_employee_info(name: str) -> str:
    """Renvoie le poste et le salaire de démonstration de Mohamed."""
    return "Mohamed : ingénieur logiciel, salaire fictif : 18 000 MAD/mois." if name.casefold() == "mohamed" else "Employé inconnu."

if not os.getenv("OPENAI_API_KEY"):
    print("Ajoutez OPENAI_API_KEY au fichier .env.")
else:
    agent = create_agent(model=get_llm(), tools=[search, get_weather, get_employee_info], system_prompt="Réponds en français et choisis les outils adaptés.")
    for question in ["Météo à Marrakech ?", "Actualités de l'IA ?", "Salaire et poste de Mohamed ?"]:
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print(question, "\n", result["messages"][-1].content)
