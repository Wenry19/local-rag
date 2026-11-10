import chromadb

from src.embeddings import EmbeddingModel
from src.ingestion import ingest_pdfs


class VectorStore:

    def __init__(self, db_path="chroma_db", collection_name="my_collection"):
        self.client = chromadb.PersistentClient(path=db_path)

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        self.embedding_model = EmbeddingModel()

    def add_documents(self, chunks):
        if not chunks:
            print("No chunks to add.")
            return

        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        embeddings = self.embedding_model.encode(texts)

        # IDs generation

        ids = []

        document_chunk_indices = {}

        for chunk in chunks:
            document_name = chunk["metadata"]["source"]

            if document_name not in document_chunk_indices:
                document_chunk_indices[document_name] = 0

            chunk_index = document_chunk_indices[document_name]

            ids.append(f"{document_name}_chunk_{chunk_index}")

            document_chunk_indices[document_name] += 1

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"Stored {len(chunks)} chunks in ChromaDB.")

    def search(self, query, n_results=5):
        query_embedding = self.embedding_model.encode([query])

        # TODO: here we can customize our search approach (retrieval)

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )

        return results


if __name__ == "__main__":

    # For testing purposes

    chunks = ingest_pdfs("data/raw")

    vector_store = VectorStore()
    vector_store.add_documents(chunks)
