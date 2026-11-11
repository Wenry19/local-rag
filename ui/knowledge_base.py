import streamlit as st

from src.vector_store import VectorStore

def manage_knowledge_base(collection_name):

    st.header("Knowledge Base Explorer")

    collection_exists = False

    try:
        
        vector_store = VectorStore()

        if vector_store.check_if_collection_exists(collection_name):

            collection_exists = True

            vector_store.load_collection(collection_name)

            collection = vector_store.collection
            total_chunks = collection.count()

            # Knowledge Base Statistics

            col1, col2 = st.columns(2)

            col1.metric("Total chunks", total_chunks)
            col2.metric("Collection", collection_name)

            st.divider()

            if total_chunks == 0:
                st.info("The collection is empty.")

            else:

                # Filter by Documents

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

                # Delete Entire Document

                if selected_document != "All documents":

                    st.warning(
                        f"Selected document: {selected_document}"
                    )

                    if st.button(
                        "Delete all chunks from this document",
                        type="secondary"
                    ):
                        collection.delete(
                            where={"source": selected_document}
                        )

                        st.success("Document chunks deleted!")

            st.divider()
            
            # Retrieve Chunks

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

            # Display Chunks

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
    
        else:
            st.info(f"The collection {collection_name} does not exist.")

    except Exception as e:
        st.error(f"An error occurred: {e}")

    return collection_exists, vector_store
    
def semantic_search(vector_store):

    st.subheader("Semantic Search")

    try:
        search_query = st.text_input(
            "Search the knowledge base",
            placeholder="For example: How does self-attention work?"
        )

        if st.button("Search ChromaDB") and search_query.strip():

            results = vector_store.search(
                search_query,
                n_results=min(5, vector_store.collection.count()) # TODO
            )

            for i, document in enumerate(results["documents"][0]):

                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]

                with st.expander(
                    f"Result {i + 1} | "
                    f"{metadata['source']} | "
                    f"Page {metadata['page']}"
                ):

                    st.write(f"**Cosine distance:** {distance:.4f}")

                    st.write(document)

    except Exception as e:
        st.error(f"An error occurred: {e}")
    
def danger_zone(vector_store):

    collection_name = vector_store.collection.name
    total_count = vector_store.collection.count()

    with st.expander("⚠️ Danger zone - Delete collection"):
    
        st.warning(
            f"This will permanently delete the collection "
            f"'{collection_name}', including all {total_count} chunks "
            "and its metadata. Original files will remain."
        )

        if st.button(
            "Delete collection",
            type="secondary",
            key="delete_collection"
        ):
            st.session_state["pending_delete_all"] = collection_name

        if st.session_state.get("pending_delete_all") == collection_name:

            st.error("Are you sure? This operation cannot be undone.")

            col_confirm, col_cancel = st.columns(2)

            with col_confirm:
                if st.button(
                    "Confirm: Delete collection",
                    type="primary",
                    key="confirm_delete_all"
                ):

                    try:

                        vector_store.client.delete_collection(
                            name=collection_name
                        )

                        del st.session_state["pending_delete_all"]

                        st.success(f"Collection '{collection_name}' deleted!")
                        st.rerun()

                    except Exception as e:
                        st.error(f"An error occurred: {e}")

            with col_cancel:
                if st.button(
                    "Cancel",
                    key="cancel_delete_all"
                ):
                    del st.session_state["pending_delete_all"]
                    st.rerun()

def render_knowledge_base(config):

    collection_exists, vector_store = manage_knowledge_base(
        config["knowledge_base_dict"]["collection_name"]
    )

    if collection_exists:
        st.divider()
        semantic_search(vector_store)
        st.divider()
        danger_zone(vector_store)
