import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from src.agent.workflow import build_graph


load_dotenv(".env")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

agent = build_graph(
    llm,
    backend="actor_edge",
    snapshot_path="actor_edge_graph.pkl",
)

question = (
    "Which quarter of 2023 was the most volatile in the relationship "
    "between the United States and China, and which was the least volatile?"
)

result = agent.invoke({
    "messages": [
        HumanMessage(content=question)
    ]
})


print("\n--- Agent Trace ---")

for message in result["messages"]:

    if message.type == "human":
        print("\nUSER:")
        print(message.content)

    elif message.type == "ai":
        if getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                print("\nAGENT TOOL CALL:")
                print("Tool:", call["name"])
                print("Arguments:", call["args"])
        else:
            print("\nFINAL ANSWER:")
            print(message.content)

    elif message.type == "tool":
        print("\nTOOL RESULT:")
        print("Tool:", message.name)
        print(message.content)