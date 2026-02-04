try:
    from .storage_manager import StorageManager
    from .config import CHILD_CHUNK_OVERLAP, CHILD_CHUNK_SIZE, PARENT_CHUNK_OVERLAP, PARENT_CHUNK_SIZE
except ImportError:
    from storage_manager import StorageManager
    from config import CHILD_CHUNK_OVERLAP, CHILD_CHUNK_SIZE, PARENT_CHUNK_OVERLAP, PARENT_CHUNK_SIZE

from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

class Retriever:
    def __init__(self):
        self.storage_manager = StorageManager()
        self.doc_store = self.storage_manager.get_docstore
        self.vector_store = self.storage_manager.get_vectorstore
        
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=PARENT_CHUNK_SIZE, 
            chunk_overlap=PARENT_CHUNK_OVERLAP, 
            separators=["\n\n\n", "\n\n", "\n", ". "]
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHILD_CHUNK_SIZE, 
            chunk_overlap=CHILD_CHUNK_OVERLAP, 
            separators=["\n\n", "\n", ". ", ", ", " ", ""]
        )

    def get_retriever(self):
        """Return a ParentDocumentRetriever"""
        retriever = ParentDocumentRetriever(
            vectorstore=self.vector_store,
            docstore=self.doc_store,
            child_splitter=self.child_splitter,
            parent_splitter=self.parent_splitter
        )
        return retriever
    
    def retrieve_docs(self, query:str, k:int=4):

        search_results = self.vector_store.similarity_search_with_score(query, k*2)

        seen_doc_ids = set()
        unique_docs = []

        for doc, score in search_results:
            doc_id = doc.metadata.get("doc_id")
            
            # If we have doc_id, check for duplicates
            if doc_id and doc_id in seen_doc_ids:
                continue
            
            if doc_id:
                seen_doc_ids.add(doc_id)
            
            unique_docs.append({
                "document": doc,
                "score": score,
                "matched_child": doc.page_content[:100] })
        
        return unique_docs[:k]  

                