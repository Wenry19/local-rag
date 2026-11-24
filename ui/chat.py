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
        height=500,
        key="instructions"
    )

    if st.button("Save Instructions"):
        save_instructions(Path(instructions_file), st.session_state.instructions)
        st.success("Instructions saved successfully!")

    return instructions

def query(vector_store, model_name, num_retrieved_chunks, instructions):

    st.header("Ask a question")

    collection_name = st.session_state.vector_store.collection.name
    st.info(f"Using knowledge base: **{collection_name}**")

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
            with st.spinner("Retrieving relevant documents..."):

                document_count = vector_store.collection.count()

                if document_count == 0:
                    st.error("The selected knowledge base is empty.")

                else:
                    results = vector_store.search(
                        query,
                        n_results=min(num_retrieved_chunks, document_count)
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

def render_chat(config):

    vector_store = st.session_state.vector_store

    instructions = display_instructions(
        config["instructions_dict"]["instructions_file"]
    )

    st.divider()

    query(
        vector_store=vector_store,
        model_name=config["model_dict"]["model_name"],
        num_retrieved_chunks=config["retrieval_dict"]["num_retrieved_chunks"],
        instructions=instructions
    )
