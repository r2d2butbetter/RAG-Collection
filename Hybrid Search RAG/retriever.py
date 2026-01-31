

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain.tools import tool

def create_hybrid_retriever():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = Chroma("vector-db", embeddings, "./chroma_db")

    all_docs = vector_store.get()

    docs=[]
    for doc, meta in zip(all_docs["documents"], all_docs["metadatas"]):
        docs.append(Document(page_content=doc, metadata=meta))

    bm25 = BM25Retriever.from_documents(docs, k=5)
    vector = vector_store.as_retriever(search_kwargs={"k":5})

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25, vector], 
        weights=[0.5, 0.5]
    )                                
    
    return hybrid_retriever



def create_tool(hybrid_retriever: EnsembleRetriever):
    
    @tool(response_format="content_and_artifact")
    def retrieve_context(query: str):
        """Retrieve information from the documentation using BM25+Vector search"""
        retrieved_docs = hybrid_retriever.invoke(query)

        serialized = "\n\n".join(
            f"Source: {doc.metadata}\nContent: {doc.page_content}"
            for doc in retrieved_docs
        )
        return serialized, retrieved_docs
    
    return retrieve_context



if __name__=="__main__":
    retriever = create_hybrid_retriever()
    tool = create_tool(retriever)
    query = "What is NIKE"

    out = tool.invoke(query)

    print(out)
