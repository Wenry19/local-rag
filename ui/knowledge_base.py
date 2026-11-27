import streamlit as st
from pathlib import Path

from ui.resources import get_vector_store
from src.ingestion import ingest_pdf

def get_existing_documents(vector_store):
    all_data = vector_store.collection.get(
        include=["metadatas"]
    )

    existing_documents = sorted({
        metadata["source"]
        for metadata in all_data["metadatas"]
        if metadata and "source" in metadata
    })

    return existing_documents

def check_new_documents(existing_documents):

    new_documents = []
    
    files_directory = st.text_input(
        "Files directory",
        value="data/raw"
    )

    if not Path(files_directory).is_dir():
        st.sidebar.error("Directory does not exist.")
    else:
        new_documents = [ # TODO: only pdf?
            doc
            for doc in Path(files_directory).glob("*.pdf")
            if doc.name not in existing_documents
        ]

    return new_documents

def delete_entire_document(collection, selected_document):
    if selected_document != "All documents":
    
        st.info(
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
            st.rerun()

def display_chunks(collection, selected_document):

    total_chunks = collection.count()
    
    if total_chunks == 0:
        st.info("No chunks available.")
        return

    # Pagination configuration
    col1, col2 = st.columns([1, 2])

    with col1:
        chunks_per_page = st.selectbox(
            "Chunks per page",
            options=[10, 20, 50],
            index=0
        )

    total_pages = (total_chunks - 1) // chunks_per_page + 1

    with col2:
        page = st.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1
        )

    # Retrieve only the chunks for the current page
    offset = (page - 1) * chunks_per_page

    if selected_document == "All documents":
        filtered_data = collection.get(
            limit=chunks_per_page,
            offset=offset,
            include=["documents", "metadatas"]
        )
    else:
        filtered_data = collection.get(
            limit=chunks_per_page,
            offset=offset,
            where={"source": selected_document},
            include=["documents", "metadatas"]
        )

    st.write(
        f"Showing {offset + 1}-{offset + len(filtered_data['ids'])} "
        f"of {total_chunks} chunks"
    )

    for i, chunk_id in enumerate(filtered_data["ids"]):

        metadata = filtered_data["metadatas"][i]
        document = filtered_data["documents"][i]

        source = metadata.get("source", "Unknown")
        page_number = metadata.get("page", "Unknown")

        with st.expander(
            f"{chunk_id} | {source} | Page {page_number}"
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

def display_knowledge_base_stats(vector_store):

    st.header("Knowledge Base Statistics")

    collection_name = vector_store.collection.name
    total_chunks = vector_store.collection.count()

    metadata = vector_store.collection.metadata
    chunk_size = metadata["chunk_size"]
    chunk_overlap = metadata["chunk_overlap"]

    col1, col2 = st.columns(2)

    col1.metric("Collection", collection_name)
    col2.metric("Total chunks", total_chunks)
    
    col3, col4 = st.columns(2)

    col3.metric("Chunk size", chunk_size)
    col4.metric("Chunk overlap", chunk_overlap)

def filter_documents(vector_store, documents):
    st.header("Knowledge Base Explorer")
    collection = vector_store.collection
    selected_document = st.selectbox(
        "Filter by document",
        ["All documents"] + documents
    )
    delete_entire_document(collection, selected_document)
    display_chunks(collection, selected_document)
   
def semantic_search(vector_store, num_retrieved_chunks):

    st.header("Semantic Search")

    search_query = st.text_input(
        "Search the knowledge base",
        placeholder="For example: How does self-attention work?"
    )

    if st.button("Search ChromaDB") and search_query.strip():

        results = vector_store.search(
            search_query,
            n_results=min(
                num_retrieved_chunks,
                vector_store.collection.count()
            )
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

def update_konwledge_base(vector_store, existing_documents):

    st.header("Update Knowledge Base")

    new_documents = check_new_documents(existing_documents)

    if new_documents:
        st.info(
            "New documents detected:\n\n" +
            "\n".join(f"- {doc}" for doc in new_documents)
        )
    else:
        st.success("Your knowledge base is up to date.")

    # Retrieve the existing chunking configuration
    metadata = vector_store.collection.metadata
    chunk_size = metadata["chunk_size"]
    chunk_overlap = metadata["chunk_overlap"]

    st.caption(
        f"Chunk size: {chunk_size} | Chunk overlap: {chunk_overlap}"
    )

    if st.button(
        "Update database with new files",
        type="secondary"
    ):
        with st.spinner("Processing new documents..."):

            new_chunks = []

            for document in new_documents:
                _, chunks = ingest_pdf(
                    document,
                    chunk_size=chunk_size,
                    overlap=chunk_overlap
                )

                new_chunks.extend(chunks)

            if not new_chunks:
                st.warning("No chunks were extracted from the new documents.")

            else:
                vector_store.add_chunks(new_chunks)

                st.success(
                    f"Successfully added {len(new_documents)} documents "
                    f"({len(new_chunks)} chunks) to the knowledge base!"
                )

                st.rerun()
 
def danger_zone(vector_store):

    total_count = vector_store.collection.count()
    collection_name = vector_store.collection.name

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
            st.session_state["pending_delete_collection"] = collection_name

        if st.session_state.get("pending_delete_collection") == collection_name:

            st.error("Are you sure? This operation cannot be undone.")

            col_confirm, col_cancel = st.columns(2)

            with col_confirm:
                if st.button(
                    "Confirm: Delete collection",
                    type="primary",
                    key="confirm_delete_collection"
                ):

                    vector_store.client.delete_collection(
                        name=collection_name
                    )

                    del st.session_state["pending_delete_collection"]

                    st.session_state.vector_store = None

                    get_vector_store.clear() # clear cache

                    st.success(f"Collection '{collection_name}' deleted!")
                    st.rerun()

            with col_cancel:
                if st.button(
                    "Cancel",
                    key="cancel_delete_collection"
                ):
                    del st.session_state["pending_delete_collection"]
                    st.rerun()

def render_knowledge_base():

    vector_store = st.session_state.vector_store

    display_knowledge_base_stats(vector_store)

    if vector_store.collection.count() == 0:
        st.info("The collection is empty.")
    else:

        existing_documents = get_existing_documents(vector_store)

        st.divider()
        filter_documents(
            vector_store,
            existing_documents
        )

        st.divider()
        semantic_search(
            vector_store,
            st.session_state.num_retrieved_chunks
        )

        st.divider()
        update_konwledge_base(
            vector_store,
            existing_documents
        )

        st.divider()
        danger_zone(vector_store)
