import streamlit as st

from ui.sidebar import render_sidebar
from ui.chat import render_chat
from ui.knowledge_base import render_knowledge_base


def main():

    st.set_page_config(
        page_title="Local RAG",
        page_icon="📚",
        layout="wide"
    )

    st.title("Local RAG")
    st.caption("Ask questions about your local knowledge base.")

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "model_name" not in st.session_state:
        st.session_state.model_name = None

    # Sidebar configuration
    render_sidebar()

    if not st.session_state.vector_store:
        st.info("Please load a ChromaDB database using the sidebar to start using the application.")
    elif not st.session_state.model_name:
        st.info("Please select an Ollama model from the sidebar to start using the application.")
    else:
        # Main interface
        tab_chat, tab_knowledge = st.tabs([
            "💬 RAG Chat",
            "🗄️ Knowledge Base"
        ])

        with tab_chat:
            render_chat()

        with tab_knowledge:
            render_knowledge_base()

if __name__ == "__main__":
    main()
