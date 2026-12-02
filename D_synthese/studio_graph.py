"""Point d'entrée compilé de LangGraph Studio pour le service PX-200."""
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from D_synthese.orchestrator import create_graph

graph = asyncio.run(create_graph())
