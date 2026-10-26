from src.agent.workflow import build_graph


graph = build_graph()

result = graph.invoke(
    {
        "question": "What is the most recent US-Canada event before June 15, 2023?",
        "answer": "",
    }
)

print(result)