"""Mémoire d'agent isolée par thread_id."""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_factory import get_llm

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
if not os.getenv("OPENAI_API_KEY"):
    print("Ajoutez OPENAI_API_KEY au fichier .env.")
else:
    agent = create_agent(model=get_llm(), tools=[], system_prompt="Réponds en français.", checkpointer=InMemorySaver())
    mohamed = {"configurable": {"thread_id": "mohamed"}}
    other = {"configurable": {"thread_id": "autre"}}
    for config, question in [(mohamed, "Mon nom est Mohamed."), (mohamed, "C'est quoi mon nom ?"), (other, "C'est quoi mon nom ?")]:
        result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
        print(result["messages"][-1].content)
