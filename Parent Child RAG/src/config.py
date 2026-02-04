import os
from pathlib import Path

PARENT_CHUNK_SIZE = 2000
PARENT_CHUNK_OVERLAP = 200

CHILD_CHUNK_SIZE = 400
CHILD_CHUNK_OVERLAP = 40


BASE_DIR = Path(__file__).parent.parent
STORAGE_DIR = BASE_DIR / "storage"
DATA_DIR = BASE_DIR / "data"

VECTOR_DB_PATH = str(STORAGE_DIR / "chroma_db")
DOC_STORE_PATH = str(STORAGE_DIR / "doc_store")

EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
