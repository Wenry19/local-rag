import streamlit as st
from pathlib import Path

from src.generation import Generator

def load_instructions(instructions_file):
    if instructions_file.exists():
        return instructions_file.read_text(encoding="utf-8")

    return ""

def save_instructions(instructions_file, instructions):
    instructions_file.parent.mkdir(parents=True, exist_ok=True)
    instructions_file.write_text(instructions, encoding="utf-8")

def display_instructions(instructions_file):

    st.header("Instructions")

    instructions = st.text_area(
        "Instructions",
        value=load_instructions(Path(instructions_file)),
        height=500
    )

    if st.button("Save Instructions"):
        save_instructions(Path(instructions_file), instructions)
        st.success("Instructions saved successfully!")

    return instructions

def display_current_configuration(vector_store, model_name, num_retrieved_chunks):

    st.header("Current configuration")

    collection = vector_store.collection
    metadata = collection.metadata

    configuration = {
        "Setting": [
            "Model",
            "Knowledge base",
            "Chunk size",
            "Chunk overlap",
            "Retrieved chunks"
        ],
        "Value": [
            str(model_name),
            str(collection.name),
            f"{metadata['chunk_size']} words",
            f"{metadata['chunk_overlap']} words",
            str(num_retrieved_chunks)
        ]
    }

    st.dataframe(configuration, hide_index=True, width='stretch')

def query(vector_store, model_name, num_retrieved_chunks, instructions):

    st.header("Ask a question")

    query = st.text_area(
        "Your question",
        placeholder="For example: What is the main contribution of the Transformer architecture?",
        height=100
    )

    if st.button("Generate Answer", type="primary"):

        if not query.strip():
            st.warning("Please enter a question.")

        else:
            document_count = vector_store.collection.count()

            if document_count == 0:
                st.error("The selected knowledge base is empty.")

            else:
                # Retrieve relevant documents
                with st.spinner("Retrieving relevant documents..."):
                    search_results = vector_store.search(
                        query,
                        n_results=min(num_retrieved_chunks, document_count)
                    )

                    retrieved_chunks = []

                    for i in range(len(search_results["documents"][0])):
                        retrieved_chunks.append({
                            "text": search_results["documents"][0][i],
                            "metadata": search_results["metadatas"][0][i]
                        })

                    generator = Generator(model_name=model_name)

                    prompt = generator.build_prompt(
                        query=query,
                        retrieved_chunks=retrieved_chunks,
                        instructions=instructions
                    )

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

def render_chat():

    instructions = display_instructions(
        st.session_state.instructions_file
    )

    st.divider()

    display_current_configuration(
        vector_store=st.session_state.vector_store,
        model_name=st.session_state.model_name,
        num_retrieved_chunks=st.session_state.num_retrieved_chunks
    )

    st.divider()

    query(
        vector_store=st.session_state.vector_store,
        model_name=st.session_state.model_name,
        num_retrieved_chunks=st.session_state.num_retrieved_chunks,
        instructions=instructions
    )
