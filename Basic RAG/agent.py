from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = Chroma(
    collection_name="vector-db", 
    persist_directory="chroma_db", 
    embedding_function=embeddings
)

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=5)
    
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

tools = [retrieve_context]
model = init_chat_model(model="llama3.2", model_provider="ollama")

prompt = (
    "You have access to a tool that retrieves context from a legal document. "
    "You may use the tool as much as possible to get answers. "
    "Please refuse to answer if you don't find the answer from the legal document."
)

agent = create_agent(model=model, tools=tools, system_prompt=prompt)

if __name__ == "__main__":
    query = "What trademarks and patents does NIKE have?"
    
    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        event["messages"][-1].pretty_print()