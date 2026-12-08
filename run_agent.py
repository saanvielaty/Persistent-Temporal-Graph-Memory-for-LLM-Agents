import argparse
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

parser = argparse.ArgumentParser()
parser.add_argument(
    "--backend",
    choices=["event_node", "actor_edge", "vector"],
    default="actor_edge",
)
parser.add_argument(
    "--retrieval-k",
    default="200",
    help="Vector backend only: candidates fetched per query, or 'all'.",
)
args = parser.parse_args()

SNAPSHOTS = {
    "event_node": "temporal_graph_memory.json",
    "actor_edge": "actor_edge_graph.pkl",
    "vector": "vector_memory",
}

retrieval_k = None if args.retrieval_k == "all" else int(args.retrieval_k)

agent = build_graph(
    llm,
    backend=args.backend,
    snapshot_path=SNAPSHOTS[args.backend],
    retrieval_k=retrieval_k,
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
            content = message.content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                )
            print(content)

    elif message.type == "tool":
        print("\nTOOL RESULT:")
        print("Tool:", message.name)
        print(message.content)