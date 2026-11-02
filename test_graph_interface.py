from src.memory.graph_interface import GraphMemoryInterface
from src.tools.event_retrieval import get_events


class MockGraphMemory:
    def get_events_in_window(
        self,
        actor1,
        actor2,
        start_date,
        end_date,
        quad_class=None,
        bidirectional=True,
    ):
        return [
            {
                "actor1": actor1,
                "actor2": actor2,
                "start_date": start_date,
                "end_date": end_date,
                "event": "Mock graph event",
            }
        ]


mock_graph = MockGraphMemory()
graph_interface = GraphMemoryInterface(mock_graph)

results = get_events(
    graph_interface=graph_interface,
    actor1="USA",
    actor2="CAN",
    start_date="2023-01-01",
    end_date="2023-06-15",
)

print(results)