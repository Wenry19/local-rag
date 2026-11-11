import chromadb

from src.embeddings import EmbeddingModel
from src.ingestion import ingest_pdfs


class VectorStore:

    def __init__(self, db_path="chroma_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embedding_model = EmbeddingModel()

    def check_if_collection_exists(self, collection_name):
        return collection_name in [
            collection.name for collection in self.client.list_collections()
        ]

    def load_collection(self, collection_name):
        self.collection = self.client.get_collection(name=collection_name)

    def create_collection(self, collection_name="my_collection", chunk_size=500, chunk_overlap=50):
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap
            }
        )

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
