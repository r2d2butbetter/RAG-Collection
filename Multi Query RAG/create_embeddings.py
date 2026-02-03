from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


class CreateEmbeddings:
    def __init__(self, model: str="nomic-embed-text", db_dir: str="chroma_db"):
        self.embeddings = OllamaEmbeddings(model=model)
        self.vector_store = Chroma(collection_name="vector-db", embedding_function=self.embeddings, persist_directory=db_dir)

    
    def parse_and_split_docs(self, filepath:str = "./nikedocs.pdf") -> list[Document]:
        loader = PyPDFLoader(filepath)
        document = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        split_docs = splitter.split_documents(document)

        return split_docs

    def populate_vector_db(self, docs:list[Document] =None):
        if not docs:
            docs = self.parse_and_split_docs()
        ids = self.vector_store.add_documents(docs)
        print(f"{len(ids)} documents added to the vector DB")


if __name__ == "__main__":
    create_embeddings = CreateEmbeddings()
    create_embeddings.populate_vector_db()
