# Nike Legal Document RAG System

A very basic Retrieval Augmented Generation (RAG) system that allows you to query a document using local AI models through Ollama and LangChain.

## Features

- **Document Processing**: Automatically loads and processes Nike's 10-K PDF documents
- **Local AI Models**: Uses Ollama for both embeddings and language generation
- **Vector Search**: ChromaDB for efficient similarity search across document chunks
- **Intelligent Agent**: LangChain agent that retrieves relevant context before answering
- **Source Attribution**: Provides source metadata for transparency and verification

## Architecture

```
PDF Document (Nike 10-K) 
    ↓
Text Splitting & Chunking
    ↓
Ollama Embeddings (nomic-embed-text)
    ↓
ChromaDB Vector Store
    ↓
LangChain Agent + Ollama LLM (llama3.2)
    ↓
Contextual Responses
```

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.com/) installed and running
- Nike 10-K PDF document (`nke-10k-2023.pdf`)

### Required Ollama Models

Install the following models in Ollama:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Usage

### Step 1: Create Vector Embeddings

First, process the Nike 10-K document and create embeddings:

```bash
python create_embeddings.py
```

### Step 2: Query the Agent

Run the agent to ask questions about Nike's legal documents:

```bash
python agent.py
```
---

