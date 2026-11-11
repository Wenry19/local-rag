import streamlit as st
from pathlib import Path
import ollama

from src.ingestion import ingest_pdfs
from src.vector_store import VectorStore

def instructions_config():

    st.sidebar.header("Instructions")

    instructions_file = st.sidebar.text_input(
        "Instructions file",
        value="config/instructions.md"
    )

    return {
        "instructions_file": instructions_file
    }

def knowledge_base_config():
    
    st.sidebar.header("Knowledge Base")

    files_directory = st.sidebar.text_input(
        "Files directory",
        value="data/raw"
    )

    collection_name = st.sidebar.text_input(
        "ChromaDB collection name",
        value="my_collection"
    )

    chunk_size = st.sidebar.number_input(
        "Chunk size (words)",
        min_value=100,
        max_value=2000,
        value=500,
        step=50
    )

    chunk_overlap = st.sidebar.number_input(
        "Chunk overlap (words)",
        min_value=0,
        max_value=500,
        value=50,
        step=10
    )

    if st.sidebar.button("Update Knowledge Base", use_container_width=True):
    
        if not Path(files_directory).is_dir():
            st.sidebar.error("Directory does not exist.")

        elif not collection_name.strip():
            st.sidebar.error("Please provide a collection name.")

        else:
            with st.spinner("Processing files and updating ChromaDB..."):

                try:
                    vector_store = VectorStore()

                    if vector_store.check_if_collection_exists(collection_name):
                        vector_store.load_collection(collection_name)
                    else:
                        vector_store.create_collection(
                            collection_name=collection_name,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap
                        )

                    # Check chunking configuration
                    stored_metadata = vector_store.collection.metadata

                    stored_chunk_size = stored_metadata.get("chunk_size")
                    stored_chunk_overlap = stored_metadata.get("chunk_overlap")

                    if (stored_chunk_size != chunk_size or
                        stored_chunk_overlap != chunk_overlap):

                        st.sidebar.error(
                            f"The selected chunking configuration differs from the "
                            f"existing collection.\n\n"
                            f"**Stored:** {stored_chunk_size} / {stored_chunk_overlap}\n\n"
                            f"**Selected:** {chunk_size} / {chunk_overlap}\n\n"
                            "Continuing may result in inconsistent chunking strategies. "
                            "Consider clearing the collection first."
                        )

                    else:

                        chunks = ingest_pdfs(
                            files_directory,
                            chunk_size=chunk_size,
                            overlap=chunk_overlap
                        )

                        if not chunks:
                            st.sidebar.warning("No chunks found.")
                        else:
                            vector_store.add_documents(chunks)
                            st.sidebar.success(
                                f"Successfully indexed {len(chunks)} chunks!"
                            )

                except Exception as e:
                    st.sidebar.error(f"An error occurred: {e}")

    return {
        "files_directory": files_directory,
        "collection_name": collection_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap
    }

def model_config():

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

    return {
        "model_name": model_name
    }

def render_sidebar():

    instructions_dict = instructions_config()
    st.sidebar.divider()
    knowledge_base_dict = knowledge_base_config()
    st.sidebar.divider()
    model_dict = model_config()

    return {
        "instructions_dict": instructions_dict,
        "knowledge_base_dict": knowledge_base_dict,
        "model_dict": model_dict
    }
