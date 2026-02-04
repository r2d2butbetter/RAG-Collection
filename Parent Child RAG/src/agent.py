from langchain.agents import create_agent
from langchain_ollama import ChatOllama

sysprompt = (
    "You have access to a tool that retrieves context using hybrid search. "
    "You may use the tool as much as possible to get answers. "
    "Please refuse to answer if you don't find the answer from the document."
)

def create_rag_agent(tools: list, model:str="llama3.2"):
    model = ChatOllama(model=model)
    agent = create_agent(tools=tools, model=model, system_prompt=sysprompt)

    return agent