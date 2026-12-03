"""Interface de support PX-200 avec image jointe, traces d'outils et sources."""
import asyncio
import uuid
from pathlib import Path
import streamlit as st
from PIL import Image
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from D_synthese.orchestrator import create_graph

DATA_DIR = Path(__file__).parent / "data"
USER_IMAGE_DIR = DATA_DIR / "user_images"
MAX_IMAGE_SIDE = 1280  # limite la taille envoyée au modèle vision


@st.cache_resource
def load_graph():
    """Charge le graphe et ses outils MCP une fois par processus Streamlit."""
    return asyncio.run(create_graph(checkpointer=InMemorySaver()))


def save_image(uploaded) -> tuple[str, Image.Image]:
    """Enregistre l'image téléversée sous un nom unique et retourne (image_ref, image)."""
    USER_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    image = Image.open(uploaded).convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    image_ref = f"{uuid.uuid4().hex}.png"
    image.save(USER_IMAGE_DIR / image_ref, format="PNG")
    return image_ref, image


st.set_page_config(page_title="Support PX-200", page_icon="🖨️")
st.title("Service après-vente PX-200")
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
for chat_item in st.session_state.chat_messages:
    with st.chat_message(chat_item["role"]):
        st.markdown(chat_item["content"])

uploaded_image = st.file_uploader(
    "Joindre une photo du voyant ou du pictogramme (facultatif)",
    type=["png", "jpg", "jpeg"],
)
image_ref = None
if uploaded_image:
    image_ref, preview = save_image(uploaded_image)
    st.image(preview, caption="Image jointe à cette demande", width=300)
    st.caption("Retirez l'image avec la croix si la prochaine question ne la concerne pas.")

question = st.chat_input("Décrivez votre problème PX-200…")
if question:
    st.session_state.chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    try:
        graph = load_graph()
        messages = [
            HumanMessage(content=item["content"]) if item["role"] == "user" else AIMessage(content=item["content"])
            for item in st.session_state.chat_messages
        ]
        initial = {
            "messages": messages, "image_ref": image_ref, "categorie": None, "next": "",
            "final_answer": None, "steps": 0, "agents_called": [], "tool_calls": [], "sources": [],
        }
        with st.chat_message("assistant"):
            with st.status("Analyse de la demande et appel des outils…", expanded=True) as status:
                result = asyncio.run(graph.ainvoke(
                    initial,
                    {"configurable": {"thread_id": f"{st.session_state.thread_id}-{uuid.uuid4().hex}"}},
                ))
                status.update(label=f"Catégorie : {result.get('categorie') or 'non classée'}", state="complete")
            answer = result.get("final_answer") or "La demande n'a pas abouti."
            st.markdown(answer)
            st.caption("Agent : " + ", ".join(result.get("agents_called", [])))
            if result.get("tool_calls"):
                st.caption("Outils : " + ", ".join(result["tool_calls"]))
            if result.get("sources"):
                with st.expander("Sources documentaires"):
                    for source in result["sources"]:
                        st.markdown(
                            f"{source.get('doc')} — page {source.get('page')} — "
                            f"{source.get('type')} ({source.get('ref', '')})"
                        )
        st.session_state.chat_messages.append({"role": "assistant", "content": answer})
    except Exception as exc:
        st.error(f"Impossible de joindre les agents : {exc}. Vérifiez que le serveur MCP RAG est lancé sur le port 24000.")