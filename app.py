from pathlib import Path

import ollama
import streamlit as st

from src.ingestion import ingest_pdfs
from src.vector_store import VectorStore
from src.generation import Generator

if __name__ == "__main__":

    # --------------------------------------------------
    # Page configuration
    # --------------------------------------------------

    st.set_page_config(
        page_title="Local RAG",
        page_icon="📚",
        layout="wide"
    )

    st.title("📚 Local RAG")
    st.caption("Ask questions about your local knowledge base.")


    # --------------------------------------------------
    # Sidebar: Knowledge base configuration
    # --------------------------------------------------

    st.sidebar.header("Knowledge Base")

    files_directory = st.sidebar.text_input(
        "Files directory",
        value="data/raw"
    )

    collection_name = st.sidebar.text_input(
        "ChromaDB collection name",
        value="my_collection"
    )

    if st.sidebar.button("Update Knowledge Base", use_container_width=True):

        if not Path(files_directory).is_dir():
            st.sidebar.error("Directory does not exist.")

        elif not collection_name.strip():
            st.sidebar.error("Please provide a collection name.")

        else:
            with st.spinner("Processing files and updating ChromaDB..."):

                try:
                    chunks = ingest_pdfs(files_directory)

                    if not chunks:
                        st.sidebar.warning("No PDF chunks found.")
                    else:
                        vector_store = VectorStore(
                            collection_name=collection_name
                        )

                        vector_store.add_documents(chunks)

                        st.sidebar.success(
                            f"Successfully indexed {len(chunks)} chunks!"
                        )

                except Exception as e:
                    st.sidebar.error(f"Indexing failed: {e}")


    # --------------------------------------------------
    # Sidebar: Model configuration
    # --------------------------------------------------

    st.sidebar.divider()
    st.sidebar.header("Model Configuration")

    try:
        available_models = ollama.list()

        model_names = [
            model.model if hasattr(model, "model") else model["name"]
            for model in available_models.models
        ]

    except Exception:
        model_names = []

    if model_names:

        default_model = model_names[0]

        model_name = st.sidebar.selectbox(
            "Ollama model",
            options=model_names,
            index=model_names.index(default_model)
        )

    else:
        st.sidebar.warning("Could not retrieve Ollama models.")

        model_name = st.sidebar.text_input(
            "Ollama model name"
        )


    # --------------------------------------------------
    # Main interface: Instructions and context
    # --------------------------------------------------

    st.header("Prompt Configuration")

    instructions = st.text_area(
        "Fixed instructions",
        value=(
            "You are a helpful assistant that answers questions.\n"
            "Use the provided context to answer accurately and technically.\n"
            "Tell me where did you find the information, which document and page."
        ),
        height=120
    )


    # --------------------------------------------------
    # Main interface: Query
    # --------------------------------------------------

    st.divider()
    st.header("Ask a question")

    query = st.text_area(
        "Your question",
        placeholder="For example: What is the main contribution of the Transformer architecture?",
        height=100
    )

    if st.button("Generate Answer", type="primary"):

        if not query.strip():
            st.warning("Please enter a question.")

        elif not model_name.strip():
            st.warning("Please select an Ollama model.")

        else:
            try:
                with st.spinner("Retrieving relevant documents..."):

                    vector_store = VectorStore(
                        collection_name=collection_name
                    )

                    document_count = vector_store.collection.count()

                    if document_count == 0:
                        st.error("The selected knowledge base is empty.")

                    else:
                        results = vector_store.search(
                            query,
                            n_results=min(5, document_count)
                        )

                        retrieved_chunks = []

                        for i in range(len(results["documents"][0])):
                            retrieved_chunks.append({
                                "text": results["documents"][0][i],
                                "metadata": results["metadatas"][0][i]
                            })

                        generator = Generator(model_name=model_name)

                        prompt = generator.build_prompt(
                            query=query,
                            retrieved_chunks=retrieved_chunks,
                            instructions=instructions,
                        )

                if retrieved_chunks:

                    # Display final prompt
                    st.subheader("Final Prompt")

                    with st.expander("Inspect prompt sent to Ollama"):
                        st.code(prompt, language="text")

                    # Generate answer
                    st.subheader("Answer")

                    with st.spinner("Generating answer..."):
                        answer = st.write_stream(
                            generator.generate(prompt)
                        )

                    st.session_state["last_answer"] = answer

            except Exception as e:
                st.error(f"An error occurred: {e}")
