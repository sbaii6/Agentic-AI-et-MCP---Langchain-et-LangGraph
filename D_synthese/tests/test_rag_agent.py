"""Tests ciblés du RAG multimodal sans fournisseur externe."""
from types import SimpleNamespace

from D_synthese import rag_agent


class FakeCollection:
    def query(self, **kwargs):
        return {
            "documents": [["Le voyant orange clignotant indique un bourrage papier."]],
            "metadatas": [[{"doc": "PX200_guide_utilisation.pdf", "page": 1}]],
        }


def test_image_description_searches_text_and_limits_citations(monkeypatch, tmp_path):
    queries = []

    class FakeEmbeddings:
        def embed_query(self, query):
            queries.append(query)
            return [0.0]

    class FakeClient:
        def __init__(self, path):
            pass

        def get_collection(self, name):
            return FakeCollection()

    class FakeAgent:
        def invoke(self, payload):
            assert "Description de l'image jointe" not in payload["messages"][0]["content"]
            return {
                "messages": [
                    SimpleNamespace(
                        content=(
                            "Le voyant indique un bourrage papier "
                            "[PX200_guide_utilisation.pdf, p. 1]. "
                            "[invented.pdf, p. 99]"
                        )
                    )
                ]
            }

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(rag_agent, "DB_DIR", tmp_path)
    monkeypatch.setattr(rag_agent, "describe_user_image", lambda _: ("Voyant orange clignotant.", None))
    monkeypatch.setattr(rag_agent, "PersistentClient", FakeClient)
    monkeypatch.setattr(rag_agent, "get_embeddings", FakeEmbeddings)
    monkeypatch.setattr(rag_agent, "get_llm", lambda: object())
    monkeypatch.setattr(rag_agent, "create_agent", lambda **kwargs: FakeAgent())

    result = rag_agent.run_rag("Que signifie ce voyant ?", "img_px200_01")

    assert queries == ["voyant orange clignotant"]
    assert result["answer"] == (
        "Image analysée : Voyant orange clignotant.\n\n"
        "Le voyant indique un bourrage papier [PX200_guide_utilisation.pdf, p. 1]."
    )
    assert "[invented.pdf, p. 99]" not in result["answer"]
    assert result["sources"][0]["doc"] == "PX200_guide_utilisation.pdf"


def test_extract_indicator_keywords_handles_color_and_steady_state():
    assert rag_agent.extract_indicator_keywords("Le voyant rouge est fixe.") == "voyant rouge fixe"
    assert rag_agent.extract_indicator_keywords("Voyant vert, il ne clignote pas.") == "voyant vert fixe"
