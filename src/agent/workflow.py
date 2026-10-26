from langgraph.graph import StateGraph, START, END

from src.agent.state import AgentState


def process_question(state: AgentState) -> AgentState:
    question = state["question"]

    return {
        "question": question,
        "answer": f"Received question: {question}",
    }


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("process_question", process_question)

    graph.add_edge(START, "process_question")
    graph.add_edge("process_question", END)

    return graph.compile()