from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage

from src.agent.state import AgentState
from src.memory.graph_interface import GraphMemoryInterface
from src.tools.event_retrieval import create_event_retrieval_tool
from src.tools.metrics import create_metrics_tool
from src.tools.comparison import create_comparison_tool
from src.tools.aggregation import create_aggregation_tool
from src.tools.volatility import create_volatility_tool


def build_graph(
    llm,
    backend="event_node",
    snapshot_path=None,
    retrieval_k=200,
    graph_interface=None,
):
    """
    Build the shared LangGraph agent using one selected memory backend.

    Supported backends:
    - event_node
    - actor_edge
    - vector  (FAISS vector baseline; retrieval_k = candidates fetched
               per query, None = rank every event)
    """

    if graph_interface is not None:
        # Demo may supply an already loaded, instrumented interface.
        pass
    elif backend == "event_node":
        if snapshot_path is None:
            snapshot_path = "temporal_graph_memory.json"

        graph_interface = GraphMemoryInterface.from_event_node_snapshot(
            snapshot_path
        )

    elif backend == "actor_edge":
        if snapshot_path is None:
            snapshot_path = "actor_edge_graph.pkl"

        graph_interface = GraphMemoryInterface.from_actor_edge_snapshot(
            snapshot_path
        )

    elif backend == "vector":
        if snapshot_path is None:
            snapshot_path = "vector_memory"

        graph_interface = GraphMemoryInterface.from_vector_snapshot(
            snapshot_path,
            retrieval_k=retrieval_k,
        )

    else:
        raise ValueError(
            "backend must be 'event_node', 'actor_edge', or 'vector'"
        )

    tools = [
        create_event_retrieval_tool(graph_interface),
        create_metrics_tool(graph_interface),
        create_comparison_tool(graph_interface),
        create_aggregation_tool(graph_interface),
        create_volatility_tool(graph_interface),
    ]

    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState):
        messages = state["messages"]

        response = llm_with_tools.invoke([
            SystemMessage(
                content=(
                    "You are a geopolitical temporal reasoning agent using GDELT event data. "
                    "Always ground answers in the available tools rather than relying on general knowledge. "
                    "Use ISO country codes such as USA, CHN, and CAN. "
                    "Use get_events when the question asks about specific events or actions. "
                    "Use get_metrics for aggregate statistics over one time period. "
                    "Use compare_periods when comparing two specific time periods or determining whether "
                    "a relationship improved or worsened between those periods. "
                    "Use aggregate_by_period when a question asks for monthly, quarterly, or yearly "
                    "metrics or trends across multiple periods. "
                    "Use analyze_volatility when the question specifically asks which period was most "
                    "or least volatile, when volatility was highest or lowest, or how volatility changed over time. "
                    "Goldstein variance is the project's relationship-volatility measure. "

                    "Answer strictly from information returned by the tools. "
                    "Do not add outside historical, political, diplomatic, or real-world context, "
                    "even if you know it from general knowledge. "
                    "Do not speculate about why an event was coded a certain way. "
                    "If multiple matching events are returned, report each distinct matching event "
                    "needed to answer the question. "
                    "If the tools do not provide enough information, explicitly say that the available "
                    "tool results are insufficient rather than filling in missing information. "
                     "If the tools do not provide enough information, explicitly say that the available "
                    "tool results are insufficient rather than filling in missing information. "
                    "If the tools report that a country pair or date range is outside the supported scope "
                    "(USA-CAN and USA-CHN, 2022–2024), say plainly that the dataset does not cover it. "
                    "get_events returns at most 100 events per call; for 'highest', 'first', 'last' or "
                    "'list all' questions, narrow the date window or follow next_offset to paginate. "
                    "Clearly distinguish quantitative GDELT signals from real-world diplomatic ground truth."
                )
            ),
            *messages,
        ])

        return {"messages": [response]}

    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools, handle_tool_errors=True))

    workflow.add_edge(START, "agent")

    workflow.add_conditional_edges(
        "agent",
        tools_condition,
    )

    workflow.add_edge("tools", "agent")

    return workflow.compile()
