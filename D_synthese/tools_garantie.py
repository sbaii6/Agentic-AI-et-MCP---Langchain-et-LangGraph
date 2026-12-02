"""Consultation locale et en lecture seule du registre de garantie."""
import json
from datetime import date
from pathlib import Path
from langchain.tools import tool

REGISTRY_PATH = Path(__file__).parent / "data" / "registre_garantie.json"

@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Vérifie en lecture seule la garantie d'un numéro de série PX-200 connu."""
    try:
        with REGISTRY_PATH.open("r", encoding="utf-8") as registry_file:
            registry = json.load(registry_file)
    except (OSError, json.JSONDecodeError) as exc:
        return {"erreur": f"Registre indisponible ou illisible : {exc}"}
    record = registry.get(numero_serie.strip().upper())
    if record is None:
        return {"erreur": f"Numéro de série inconnu : {numero_serie}"}
    try:
        expiration = date.fromisoformat(record["date_fin"])
    except (KeyError, ValueError):
        return {"erreur": "La date de fin du registre est invalide."}
    status = "sous garantie" if expiration >= date.today() else "expirée"
    return {"numero_serie": numero_serie.strip().upper(), **record, "statut": status}
