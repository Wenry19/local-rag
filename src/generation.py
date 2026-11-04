import ollama


class Generator:

    def __init__(self, model_name="qwen2.5:1.5b"):
        self.model_name = model_name

    def build_prompt(self, query, retrieved_chunks, instructions=""):

        context = ""

        for i, chunk in enumerate(retrieved_chunks, start=1):
            context += (
                f"\n[Source {i}]\n"
                f"Document: {chunk['metadata']['source']}\n"
                f"Page: {chunk['metadata']['page']}\n"
                f"Content: {chunk['text']}\n"
            )

        prompt = f"""
{instructions}

Retrieved context from the knowledge base:
{context}

Question:
{query}

Answer:
"""

        return prompt

    def generate(self, prompt):

        stream = ollama.generate(
            model=self.model_name,
            prompt=prompt,
            stream=True
        )

        for chunk in stream:
            yield chunk["response"]
