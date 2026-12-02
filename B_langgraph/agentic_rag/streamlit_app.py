"""Interface de conversation pour le graphe LangGraph RAG."""
import uuid
import streamlit as st
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from B_langgraph.agentic_rag.graph import build_graph

graph = build_graph(checkpointer=InMemorySaver())

st.set_page_config(page_title="Agentic RAG — LangGraph", page_icon="📚")
st.title("Agentic RAG — LangGraph")
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
for item in st.session_state.messages:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

question = st.chat_input("Posez une question sur les PDF indexés…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("Le graphe décide s’il faut rechercher…", expanded=True) as status:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            for update in graph.stream({"messages": [HumanMessage(content=question)], "documents": [], "rewrite_count": 0, "query": "", "grade": ""}, config, stream_mode="updates"):
                for node_name in update:
                    st.write(f"Étape : {node_name}")
            result = graph.get_state(config).values
            tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
            status.update(label="Recherche terminée", state="complete")
        answer = str(result["messages"][-1].content)
        st.markdown(answer)
        if tool_messages:
            with st.expander("Passages consultés"):
                for message in tool_messages:
                    st.markdown(str(message.content))
    st.session_state.messages.append({"role": "assistant", "content": answer})
