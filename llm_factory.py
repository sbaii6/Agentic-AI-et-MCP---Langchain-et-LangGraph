"""Shared LLM and embedding configuration for the project."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=True)


def get_llm(temperature: float = 0) -> ChatOpenAI:
    """Create the configured text model."""
    return ChatOpenAI(
        model=os.environ["TEXT_MODEL"],
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=temperature,
    )


def get_vision_llm(temperature: float = 0) -> ChatOpenAI:
    """Create the configured vision model."""
    return ChatOpenAI(
        model=os.environ["VISION_MODEL"],
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=temperature,
    )


def get_embeddings() -> HuggingFaceEmbeddings:
    """Create multilingual sentence-transformer embeddings."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
