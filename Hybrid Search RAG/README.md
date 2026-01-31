# Hybrid Search RAG

A retrieval-augmented generation (RAG) system that combines BM25 lexical search with vector search for improved document retrieval.

## Features

- **Hybrid Search**: Combines BM25 and vector search with equal weighting (0.5/0.5)
- **Vector Store**: ChromaDB with Ollama's nomic-embed-text embeddings
- **Agent Framework**: LangChain agent using Ollama's llama3.2 model
- **Document Processing**: PDF loader with recursive text splitting

## Setup

1. Setup an enviornment. See `requirements.txt`
2. Ensure Ollama is installed and running
3. Pull required models:
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

## Usage

1. **Create embeddings** from your PDF document:
   ```python
   python create_embeddings.py
   ```

2. **Run the RAG system**:
   ```python
   python main.py
   ```

## Files

- `create_embeddings.py` - Processes PDF documents and creates vector embeddings
- `retriever.py` - Implements hybrid retriever combining BM25 and vector search
- `agent.py` - Creates the RAG agent with system prompt
- `main.py` - Main execution file

