# local-rag: Build and Manage Your Own RAG System Locally

`local-rag` is a locally running Retrieval-Augmented Generation (RAG) application that allows users to create, manage, and query their own knowledge bases using custom documents. Its main objective is to provide a flexible, self-hosted environment for retrieving relevant information and generating context-aware answers without relying on cloud-based services.

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **Frontend / GUI** | Streamlit | Interactive user interface |
| **Vector Database** | ChromaDB | Knowledge base storage and semantic retrieval |
| **Embeddings** | Sentence Transformers | Generating text embeddings |
| **LLM Runtime** | Ollama | Running and managing local language models |
| **Language** | Python | Core application development |

## Installation

```bash
# 1. Install ollama system-wide.
curl -fsSL https://ollama.com/install.sh | sh

# 2. Download an LLM using ollama.
ollama pull qwen2.5:3b

# Note: Qwen 2.5 3B is a lightweight starting point.
# You can choose other models with different sizes and capabilities depending on your available RAM and GPU resources.
# Larger models can provide better results but generally require more computational resources.

# Important: Make sure you are in the root directory of the cloned repository before proceeding with the following steps.

# 3. Create and activate virtual environment.
python3 -m venv .venv
source .venv/bin/activate

# 4. Install Python dependencies in virtual environment.
pip install -r requirements.txt

# 5. Run application.
streamlit run app.py
```

## Use case

### 1. Prepare your documents

Place your PDF documents in a directory of your choice. These files will be used to build your knowledge base.

> **Note:** The current version only supports PDF files. Support for additional file formats is planned for future releases.

For this use case, we'll use the following research papers:

- `data/raw/AttentionIsAllYouNeed.pdf`
- `data/raw/BERT.pdf`
- `data/raw/ImprovingLanguageUnderstandingByGenerativePre-Training.pdf`
- `data/raw/LanguageModelsAreFew-ShotLearners.pdf`
- `data/raw/LanguageModelsAreUnsupervisedMultitaskLearners.pdf`

### 2. Create your own ChromaDB collection

Now that our documents are ready to be ingested and stored in ChromaDB, let's create our knowledge base using the Streamlit GUI.

When you launch the application, you should see something similar to the following:

![Create collection](docs/gifs/1_create_knowledge_base.gif)

Let's focus on the **Knowledge Base** section in the sidebar.

The following fields are available:

- **ChromaDB collection**: Select an existing collection or choose the option to create a new one. For this use case, we'll create a new collection.
- **New collection name**: Specify the name of the new collection.
- **Files directory**: Set the directory containing the PDF documents prepared in the previous step.
- **Chunk size (words)**: Define the number of words in each document chunk.
- **Chunk overlap (words)**: Define the number of overlapping words between consecutive chunks. Overlap helps preserve context across chunk boundaries.

Once you've configured these fields, click **Create/Load Knowledge Base**. The application will create a new ChromaDB collection or load the selected existing collection. For a new collection, the documents will also be ingested and stored as vector embeddings.

> **Note:** By default, ChromaDB databases are stored in the `chroma_db/` directory, which is automatically created in the project root.

### 3. Explore and update your collection

Once our ChromaDB collection has been created or loaded, we can explore and manage its contents through the **Knowledge Base** tab.

![Knowledge Base Tab Demo](docs/gifs/2_knowledge_base_demo.gif)

Here, we can inspect the stored document chunks, filter them by source, review their content, and perform semantic searches to retrieve chunks relevant to a given query. We can also delete individual chunks or remove all chunks associated with a specific document source.

Additionally, we can update our knowledge base by ingesting new PDF documents without having to recreate the entire collection, or delete the entire collection if it is no longer needed.

### 4. Configure instructions, retrieval, and model

In addition to configuring the knowledge base, we can customize how the LLM behaves by providing specific instructions tailored to our use case.

For this purpose, I've included a sample instructions file at `config/instructions.md`, which you can use as a starting point. In the sidebar, the **Instructions** section allows you to specify the path to your instructions file. You can also edit the instructions directly in the GUI and, if desired, save your changes to the file specified by that path.

![Configure instructions, retrieval and model](docs/gifs/3_config_instruct_retrieval_model.gif)

We can also customize the retrieval configuration by selecting the number of document chunks to retrieve from ChromaDB. These chunks will be provided as context to the LLM when generating an answer. You can adjust this value in the **Retrieval** section of the sidebar.

Finally, the **Model Configuration** section of the sidebar allows you to select which LLM to use for answer generation. You can choose from the models previously downloaded through Ollama.

### 5. Ask something about your files

Once everything is configured, it's time to start asking questions about your documents!

For each query, the application builds a prompt containing three main components:

1. **Instructions:** The custom instructions configured in the previous step, which guide the LLM's behaviour.
2. **Retrieved context:** The most relevant document chunks retrieved from the ChromaDB collection using semantic similarity search based on cosine distance. Each chunk also includes metadata, such as the source document and page number, allowing the LLM to reference the original research papers.
3. **User query:** The question submitted through the chat interface.

These components are combined into a single prompt and passed to the selected LLM through Ollama to generate a context-aware answer based on the retrieved information.

![Ask a Question Demo](docs/gifs/4_ask_a_question_demo.gif)

## Future Work

There are several areas in which the project could be further extended and improved:

- **Support for additional file formats:** Extend document ingestion beyond PDF files to support other formats, such as TXT, DOCX, and Markdown.
- **RAG evaluation:** Implement an evaluation framework to assess the quality and relevance of retrieved documents, as well as the accuracy and reliability of generated answers.
- **Retrieval improvements:** Explore and integrate different retrieval configurations and strategies, including alternative distance metrics, hybrid search, and reranking techniques, to improve the relevance of retrieved context.
