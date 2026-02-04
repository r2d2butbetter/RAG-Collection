import sys
import os
from pathlib import Path

script_dir = Path(__file__).parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))


from src.agent import create_rag_agent
from src.tools import init_tool
from src.config import CHAT_MODEL



if __name__ == "__main__":
    tool = init_tool()
    tools = [tool]

    agent = create_rag_agent(tools, model=CHAT_MODEL)

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit", ""]:
            break
        for event in agent.stream({"messages": [{"role": "user", "content": user_input}]}, stream_mode="values"):
            event["messages"][-1].pretty_print()


    