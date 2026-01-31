from agent import create_rag_agent
from retriever import create_hybrid_retriever, create_tool

if __name__ == "__main__":
    retriever=create_hybrid_retriever()
    tool = create_tool(retriever)

    tools = [tool]

    query = "What trademarks and patents does NIKE have?"

    agent = create_rag_agent(tools)

    for event in agent.stream( {"messages": [{"role": "user", "content": query}]}, stream_mode="values",):
        
        event["messages"][-1].pretty_print()