
import pymupdf
from pathlib import Path


def extract_pdf_pages(pdf_path):
    """Extract text from a PDF, preserving page numbers."""
    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        if text.strip():
            pages.append({
                "text": text,
                "page": page_number,
                "source": Path(pdf_path).name
            })

    return pages


def chunk_pages(pages, chunk_size=500, overlap=50):
    """Split extracted page text into overlapping word chunks."""
    chunks = []

    for page in pages:
        words = page["text"].split()

        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": page["source"],
                    "page": page["page"]
                }
            })

            start += chunk_size - overlap

    return chunks


def ingest_pdfs(pdf_directory, chunk_size=500, overlap=50):
    """Extract and chunk all PDFs in a directory."""
    all_chunks = []

    for pdf_path in Path(pdf_directory).glob("*.pdf"):
        print(f"Processing {pdf_path.name}...")

        pages = extract_pdf_pages(pdf_path)
        chunks = chunk_pages(pages, chunk_size, overlap)

        all_chunks.extend(chunks)

        print(f"  Extracted {len(pages)} pages")
        print(f"  Generated {len(chunks)} chunks")

    return all_chunks

if __name__ == "__main__":

    # For testing purposes

    chunks = ingest_pdfs(pdf_directory="data/raw",
                         chunk_size=100,
                         overlap=10)

    print(f"\nTotal chunks: {len(chunks)}")

    if chunks:
        print("\nExample chunk 1:")
        print(chunks[0]["text"])
        print("\nMetadata:")
        print(chunks[0]["metadata"])
        print("------")
        print("\nExample chunk 2:")
        print(chunks[1]["text"])
        print("\nMetadata:")
        print(chunks[1]["metadata"])
