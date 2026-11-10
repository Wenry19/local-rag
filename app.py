from pathlib import Path

import ollama
import streamlit as st

from src.ingestion import ingest_pdfs
from src.vector_store import VectorStore
from src.generation import Generator

def load_instructions(instructions_file):
    if instructions_file.exists():
        return instructions_file.read_text(encoding="utf-8")

    return ""

def save_instructions(instructions_file, instructions):
    instructions_file.parent.mkdir(parents=True, exist_ok=True)
    instructions_file.write_text(instructions, encoding="utf-8")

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

    tab_chat, tab_knowledge = st.tabs([
        "💬 RAG Chat",
        "🗄️ Knowledge Base"
    ])

    # --------------------------------------------------
    # Sidebar: Instructions configuration
    # --------------------------------------------------

    st.sidebar.header("Instructions")

    instructions_file = st.sidebar.text_input(
        "Instructions file",
        value="config/instructions.md"
    )

    # --------------------------------------------------
    # Sidebar: Knowledge base configuration
    # --------------------------------------------------

    st.sidebar.divider()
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
                    chunks = ingest_pdfs(files_directory) # TODO: chunk size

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
    # Chat tab
    # --------------------------------------------------

    with tab_chat:

        # --------------------------------------------------
        # Main interface: Instructions
        # --------------------------------------------------

        st.header("Prompt Configuration")

        instructions = st.text_area(
            "Instructions",
            value=load_instructions(Path(instructions_file)),
            height=500,
            key="instructions"
        )

        if st.button("Save Instructions"):
            save_instructions(Path(instructions_file), st.session_state.instructions)
            st.success("Instructions saved successfully!")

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
                                n_results=min(5, document_count) # TODO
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
                            st.code(prompt, language="text", wrap_lines=True)

                        # Generate answer
                        st.subheader("Answer")

                        with st.spinner("Generating answer..."):
                            answer = st.write_stream(
                                generator.generate(prompt)
                            )

                except Exception as e:
                    st.error(f"An error occurred: {e}")

    # --------------------------------------------------
    # Knowledge tab
    # --------------------------------------------------
    
    with tab_knowledge:

        st.header("Knowledge Base Explorer")

        try:
            vector_store = VectorStore(
                collection_name=collection_name
            )

            collection = vector_store.collection
            total_chunks = collection.count()

            # ------------------------------------------
            # Collection statistics
            # ------------------------------------------

            col1, col2 = st.columns(2)

            col1.metric("Total chunks", total_chunks)
            col2.metric("Collection", collection_name)

            st.divider()

            if total_chunks == 0:
                st.info("The collection is empty.")

            else:

                # --------------------------------------
                # Document selection
                # --------------------------------------

                all_data = collection.get(
                    include=["metadatas"]
                )

                documents = sorted({
                    metadata["source"]
                    for metadata in all_data["metadatas"]
                    if metadata and "source" in metadata
                })

                selected_document = st.selectbox(
                    "Filter by document",
                    ["All documents"] + documents
                )

                # --------------------------------------
                # Delete entire document
                # --------------------------------------

                if selected_document != "All documents":

                    st.warning(
                        f"Selected document: {selected_document}"
                    )

                    if st.button(
                        "Delete all chunks from this document",
                        type="secondary"
                    ):
                        st.session_state["pending_delete_document"] = (
                            selected_document
                        )

                    # Confirmation
                    if st.session_state.get("pending_delete_document") == selected_document:

                        st.error(
                            f"Are you sure you want to delete all chunks "
                            f"from {selected_document}?"
                        )

                        col_confirm, col_cancel = st.columns(2)

                        with col_confirm:
                            if st.button(
                                "Confirm deletion",
                                type="primary",
                                key="confirm_document_delete"
                            ):
                                collection.delete(
                                    where={"source": selected_document}
                                )

                                del st.session_state["pending_delete_document"]

                                st.success("Document chunks deleted!")
                                st.rerun()

                        with col_cancel:
                            if st.button(
                                "Cancel",
                                key="cancel_document_delete"
                            ):
                                del st.session_state["pending_delete_document"]
                                st.rerun()

                st.divider()

                # --------------------------------------
                # Retrieve chunks
                # --------------------------------------

                if selected_document == "All documents":
                    filtered_data = collection.get(
                        include=["documents", "metadatas"]
                    )
                else:
                    filtered_data = collection.get(
                        where={"source": selected_document},
                        include=["documents", "metadatas"]
                    )

                st.write(
                    f"Showing {len(filtered_data['ids'])} chunks"
                )

                # --------------------------------------
                # Display chunks
                # --------------------------------------

                for i, chunk_id in enumerate(filtered_data["ids"]): # TODO: what if there are a lot of chunks

                    metadata = filtered_data["metadatas"][i]
                    document = filtered_data["documents"][i]

                    source = metadata.get("source", "Unknown")
                    page = metadata.get("page", "Unknown")

                    with st.expander(
                        f"{chunk_id} | {source} | Page {page}"
                    ):

                        st.markdown("**Metadata**")

                        st.json(metadata)

                        st.markdown("**Chunk content**")

                        st.text_area(
                            "Content",
                            value=document,
                            height=200,
                            key=f"chunk_{chunk_id}",
                            disabled=True
                        )

                        if st.button(
                            "Delete this chunk",
                            key=f"delete_chunk_{chunk_id}"
                        ):

                            collection.delete(ids=[chunk_id])

                            st.success("Chunk deleted!")
                            st.rerun()

        except Exception as e:
            st.error(f"An error occurred: {e}")

        # --------------------------------------
        # Semantic search
        # --------------------------------------

        st.divider()
        
        st.subheader("Semantic Search")

        search_query = st.text_input(
            "Search the knowledge base",
            placeholder="For example: How does self-attention work?"
        )

        if st.button("Search ChromaDB") and search_query.strip():

            try:

                results = vector_store.search(
                    search_query,
                    n_results=min(5, total_chunks) # TODO
                )

                for i, document in enumerate(results["documents"][0]):

                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i]

                    with st.expander(
                        f"Result {i + 1} | "
                        f"{metadata['source']} | "
                        f"Page {metadata['page']}"
                    ):

                        st.write(f"**Cosine distance:** {distance:.4f}") # TODO: allow other types of distances

                        st.write(document)
            except Exception as e:
                st.error(f"An error occurred: {e}")

        # ------------------------------------------
        # Delete entire collection contents
        # ------------------------------------------

        st.divider()

        with st.expander("⚠️ Danger zone - Clear knowledge base"):

            st.warning(
                f"This will permanently delete all {total_chunks} chunks "
                f"from the collection '{collection_name}'. "
                "The collection itself and original files will remain."
            )

            if st.button(
                "Delete all chunks",
                type="secondary",
                key="delete_all_chunks"
            ):
                st.session_state["pending_delete_all"] = collection_name

            if st.session_state.get("pending_delete_all") == collection_name:

                st.error("Are you sure? This operation cannot be undone.")

                col_confirm, col_cancel = st.columns(2)

                with col_confirm:
                    if st.button(
                        "Confirm: Delete everything",
                        type="primary",
                        key="confirm_delete_all"
                    ):
                        all_ids = collection.get(include=[])["ids"]
                        if all_ids:
                            collection.delete(ids=all_ids)

                        del st.session_state["pending_delete_all"]

                        st.success("Knowledge base cleared!")
                        st.rerun()

                with col_cancel:
                    if st.button(
                        "Cancel",
                        key="cancel_delete_all"
                    ):
                        del st.session_state["pending_delete_all"]
                        st.rerun()
