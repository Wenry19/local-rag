import streamlit as st
import chromadb

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


@st.cache_resource
def get_embedding_model():
    return EmbeddingModel()

@st.cache_resource
def get_chroma_client(db_path="chroma_db"):
    return chromadb.PersistentClient(path=db_path)

@st.cache_resource
def get_vector_store(collection_name, db_path="chroma_db"):

    vector_store = VectorStore(
        client=get_chroma_client(db_path),
        embedding_model=get_embedding_model()
    )

    vector_store.load_collection(collection_name)

    return vector_store
