# RAG Demo

A Retrieval-Augmented Generation (RAG) pipeline built with LlamaIndex, ChromaDB, and Claude. Indexes PDF documents into a persistent vector store and answers questions about them via an interactive CLI.

## How it works

1. PDFs in the `documents/` folder are loaded and chunked on first run
2. Chunks are embedded using a local HuggingFace model (`BAAI/bge-small-en-v1.5`) and stored in ChromaDB
3. On subsequent runs, the existing index is reused — no re-indexing
4. Questions are answered by retrieving the top 5 relevant chunks and passing them to Claude Haiku

## Setup

### Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/)

### Install dependencies

```bash
pip install llama-index llama-index-llms-anthropic llama-index-embeddings-huggingface llama-index-vector-stores-chroma chromadb python-dotenv ragas
```

### Configure API key

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your_api_key_here
```

### Add documents

Place any PDF files you want to query into the `documents/` folder.

## Usage

```bash
python rag-demo.py
```

On first run, the index is built from the PDFs in `documents/` and saved to `chroma_db/`. Subsequent runs load the existing index instantly.

```
RAG pipeline ready! Type your questions below (type 'quit' to exit)

Your question: What are the main factions in the campaign?
Answer: ...

Your question: quit
```

## Stack

| Component | Library | Model/Config |
|-----------|---------|--------------|
| LLM | `llama-index-llms-anthropic` | `claude-haiku-4-5-20251001` |
| Embeddings | `llama-index-embeddings-huggingface` | `BAAI/bge-small-en-v1.5` (local) |
| Vector store | ChromaDB | Persistent (`./chroma_db`) |
| RAG framework | LlamaIndex | `similarity_top_k=5` |
| Evaluation | RAGAS | — |

## Project structure

```
RagDemo/
├── rag-demo.py        # Main script
├── documents/         # PDF source documents
├── chroma_db/         # Persistent vector store (auto-created)
└── .env               # API key (not committed)
```

## Notes

- The HuggingFace embedding model runs locally — no extra API key needed
- Delete the `chroma_db/` folder to force a full re-index
- Retrieval uses the top 5 most similar chunks (`similarity_top_k=5`)