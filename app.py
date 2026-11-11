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

    # Sidebar configuration
    config = render_sidebar()

    # Main interface
    tab_chat, tab_knowledge = st.tabs([
        "💬 RAG Chat",
        "🗄️ Knowledge Base"
    ])

    with tab_chat:
        render_chat(config)

    with tab_knowledge:
        render_knowledge_base(config)

if __name__ == "__main__":
    main()
