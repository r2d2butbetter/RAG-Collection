from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
try:
    from .config import VECTOR_DB_PATH, EMBEDDING_MODEL
except ImportError:
    from config import VECTOR_DB_PATH, EMBEDDING_MODEL
from langchain_core.stores import InMemoryStore

class StorageManager:
    def __init__(self, embedding_model:str=EMBEDDING_MODEL):
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        
    @property
    def get_vectorstore(self):
        vector_store = Chroma(
            collection_name="vector-db", 
            embedding_function=self.embeddings, 
            persist_directory=VECTOR_DB_PATH
        )

        return vector_store 

    @property
    def get_docstore(self):
        doc_store = InMemoryStore()
        return doc_store
