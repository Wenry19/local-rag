import streamlit as st
from pathlib import Path
import ollama

from src.ingestion import ingest_pdfs
from ui.resources import get_vector_store,\
                         get_chroma_client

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

    client = get_chroma_client()
    existing_collections = [
        collection.name for collection in client.list_collections()
    ]

    options = existing_collections + ["Create new collection"]

    vector_store = st.session_state.vector_store
    default_option = (
        vector_store.collection.name
        if vector_store is not None
        else None
    )

    selected_collection = st.sidebar.selectbox(
        "ChromaDB collection",
        options=options,
        index=options.index(default_option)
            if default_option in options else 0
    )

    if selected_collection == "Create new collection":

        collection_name = st.sidebar.text_input(
            "New collection name",
            value="my_collection"
        )

        if not collection_name.strip():
            st.sidebar.error("Please provide a collection name.")

        files_directory = st.sidebar.text_input(
            "Files directory",
            value="data/raw"
        )

        if not Path(files_directory).is_dir():
            st.sidebar.error("Directory does not exist.")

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
    
    else:
        collection_name = selected_collection

    # create/load collection

    if st.sidebar.button("Create/Load Knowledge Base", use_container_width=True):
    
        if collection_name in existing_collections:
            with st.spinner("Loading ChromaDB..."):
                # collection already exists
                vector_store = get_vector_store(collection_name)
        
        else:
            # create collection and add documents to it
            with st.spinner("Creating ChromaDB..."):

                client.create_collection(
                    name=collection_name,
                    metadata={
                        "hnsw:space": "cosine",
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap
                    }
                )

                vector_store = get_vector_store(collection_name)

                chunks = ingest_pdfs(
                    files_directory,
                    chunk_size=chunk_size,
                    overlap=chunk_overlap
                )

                if not chunks:
                    st.sidebar.warning("No chunks found.")
                else:
                    vector_store.add_chunks(chunks)
                    st.sidebar.success(
                        f"Successfully indexed {len(chunks)} chunks!"
                    )

        st.session_state.database_loaded = True
        st.session_state.vector_store = vector_store
        st.rerun()

def retrieval_config():

    st.sidebar.header("Retrieval")

    num_retrieved_chunks = st.sidebar.number_input(
            "Number of retrieved chunks",
            min_value=1,
            max_value=20,
            value=5,
            step=1
        )

    return {
        "num_retrieved_chunks": num_retrieved_chunks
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
    knowledge_base_config()
    st.sidebar.divider()
    retrieval_dict = retrieval_config()
    st.sidebar.divider()
    model_dict = model_config()

    return {
        "instructions_dict": instructions_dict,
        "retrieval_dict": retrieval_dict,
        "model_dict": model_dict
    }
