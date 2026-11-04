from src.vector_store import VectorStore
from src.generation import Generator


def main():

    vector_store = VectorStore()
    generator = Generator()

    query = input("\nQuery: ")

    # Retrieve relevant chunks
    results = vector_store.search(query, n_results=5)

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):
        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i]
        })

    # Generate answer
    answer = generator.generate(query, retrieved_chunks)
    # TODO: implement streaming

    print("\nAnswer:")
    print(answer)


if __name__ == "__main__":
    main()
    # TODO: implement GUI
