from uuid import uuid4
from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from .storage_manager import StorageManager
except ImportError:
    from storage_manager import StorageManager
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_community.document_loaders import PyPDFLoader
try:
    from .config import CHILD_CHUNK_OVERLAP, CHILD_CHUNK_SIZE, DATA_DIR, EMBEDDING_MODEL, DOC_STORE_PATH, PARENT_CHUNK_OVERLAP, PARENT_CHUNK_SIZE, VECTOR_DB_PATH
except ImportError:
    from config import CHILD_CHUNK_OVERLAP, CHILD_CHUNK_SIZE, DATA_DIR, EMBEDDING_MODEL, DOC_STORE_PATH, PARENT_CHUNK_OVERLAP, PARENT_CHUNK_SIZE, VECTOR_DB_PATH

class Ingestion:
    def __init__(self):
        self.storage_manager = StorageManager()
        self.doc_store = self.storage_manager.get_docstore
        self.vector_store = self.storage_manager.get_vectorstore

        self.parent_splitter = RecursiveCharacterTextSplitter(chunk_size = PARENT_CHUNK_SIZE, chunk_overlap=PARENT_CHUNK_OVERLAP, separators=["\n\n\n", "\n\n", "\n", ". "])
        self.child_splitter = RecursiveCharacterTextSplitter(chunk_size=CHILD_CHUNK_SIZE,           chunk_overlap=CHILD_CHUNK_OVERLAP, separators=["\n\n", "\n", ". ", ", ", " ", ""])
    
    
    def create_parent_child_chunks(self, documents):
        all_children =[]
        all_parents=[]

        for doc in documents:
            parent_chunks = self.parent_splitter.split_documents([doc])

            for parent_chunk in parent_chunks:
                par_id = str(uuid4())
                parent_chunk.metadata["doc_id"] = par_id
                parent_chunk.metadata["type"] = "parent"

                children_chunks = self.child_splitter.split_documents([parent_chunk])            

                for child_chunk in children_chunks:
                    child_chunk.metadata["parent_id"] = par_id
                    child_chunk.metadata["type"] = "child"
                    all_children.append(child_chunk)

                all_parents.append(parent_chunk)

        return all_parents, all_children
    
    def get_retriever(self):
        """Return a ParentDocumentRetriever"""
        retriever = ParentDocumentRetriever(
            vectorstore=self.vector_store,
            docstore=self.doc_store,
            child_splitter=self.child_splitter,
            parent_splitter=self.parent_splitter
        )
        return retriever
        
    def setup_retriever(self, documents):
        parents, children = self.create_parent_child_chunks(documents)
        
        #add parents
        parent_docs = {}
        for parent in parents:
            parent_docs[parent.metadata["doc_id"]] = parent
        self.doc_store.mset(list(parent_docs.items()))

        #add children 
        self.vector_store.add_documents(children)
        
        retriever = self.get_retriever()
        
        return retriever
    
    
    def run_ingestion(self, filepath: str=None):
        if filepath is None:
            filepath = str(DATA_DIR / "nikedocs.pdf")
        loader = PyPDFLoader(file_path=filepath)
        doc = loader.load()

        # Count chunks...
        parent_chunks = self.parent_splitter.split_documents(doc)
        child_chunks = self.child_splitter.split_documents(doc)
        
        retriever = self.get_retriever()

        print("Adding Doc to both stores")
        retriever.add_documents(doc)
        
        return len(parent_chunks), len(child_chunks)


if __name__ == "__main__":
    ingester = Ingestion()
    print("Starting document addition")
    parent_count, child_count = ingester.run_ingestion()
    print(f"Parent chunks ingested into docstore: {parent_count}")
    print(f"Child chunks ingested into vectorstore: {child_count}")
    