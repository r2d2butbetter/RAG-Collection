from MultiQueryRetriever import create_query_tool
from Agent import create_rag_agent

if __name__ == "__main__":
    tool = create_query_tool()
    tools = [tool]
    agent = create_rag_agent(tools=[tool])

    query = "What trademarks and patents does NIKE have?"

    agent = create_rag_agent(tools)

    for event in agent.stream( {"messages": [{"role": "user", "content": query}]}, stream_mode="values",):
        
        event["messages"][-1].pretty_print()
