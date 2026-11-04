import ollama


class Generator:

    def __init__(self, model_name="qwen2.5:1.5b"):
        self.model_name = model_name

    def generate(self, query, retrieved_chunks):

        # Build context from retrieved documents
        context = ""

        for i, chunk in enumerate(retrieved_chunks, start=1):
            context += (
                f"\n[Source {i}]\n"
                f"Document: {chunk['metadata']['source']}\n"
                f"Page: {chunk['metadata']['page']}\n"
                f"Content: {chunk['text']}\n"
            )

        # TODO: return metadata "directly" do not rely on the model saying/referencing it

        # Construct the prompt
        # TODO: make this customizable by the user
        prompt = f"""
You are an assistant that answers questions.

Answer the user's question using only the provided context.

Instructions:
- Be accurate and technically precise.
- If the context does not contain enough information, say so.
- Do not invent information.
- You must cite the sources using their document names and page numbers.
- Do not use references or information that it is not in the answer, like citing Figures.

Context:
{context}

Question:
{query}

Answer:
"""

        # Generate response using Ollama
        response = ollama.generate(
            model=self.model_name,
            prompt=prompt
        )

        return response["response"]
