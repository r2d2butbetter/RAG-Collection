from langchain.tools import tool
try:
    from retriever import Retriever
except:
    from .retriever import Retriever


def init_tool():
    retriever = Retriever()
    @tool
    def retrieve_docs(query: str) -> str:
        """
        Retrieve relevant documents from the knowledge base based on the query.
        """
        docs = retriever.retrieve_docs(query)
        return docs

    return retrieve_docs