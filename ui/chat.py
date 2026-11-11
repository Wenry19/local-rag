import streamlit as st
from pathlib import Path

from src.vector_store import VectorStore
from src.generation import Generator

def load_instructions(instructions_file):
    if instructions_file.exists():
        return instructions_file.read_text(encoding="utf-8")

    return ""

def save_instructions(instructions_file, instructions):
    instructions_file.parent.mkdir(parents=True, exist_ok=True)
    instructions_file.write_text(instructions, encoding="utf-8")

def show_instructions(instructions_file):

    try:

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
            
    except Exception as e:
        st.error(f"An error occurred: {e}")

    return instructions

def query(model_name, collection_name, instructions):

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

                    vector_store = VectorStore()
                    vector_store.load_collection(collection_name)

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

def render_chat(config):

    instructions = show_instructions(
        config["instructions_dict"]["instructions_file"]
    )

    st.divider()

    query(
        model_name=config["model_dict"]["model_name"],
        collection_name=config["knowledge_base_dict"]["collection_name"],
        instructions=instructions
    )
