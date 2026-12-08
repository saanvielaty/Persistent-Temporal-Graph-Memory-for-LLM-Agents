from src.memory.graph_interface import GraphMemoryInterface


graph = GraphMemoryInterface.from_event_node_snapshot(
    "temporal_graph_memory.json"
)

events = graph.get_events(
    actor1="USA",
    actor2="CHN",
    start_date="2023-01-01",
    end_date="2023-03-31",
)

print("Events:")
print(events)

metrics = graph.get_metrics(
    actor1="USA",
    actor2="CHN",
    start_date="2023-01-01",
    end_date="2023-03-31",
)

print("\nMetrics:")
print(metrics)