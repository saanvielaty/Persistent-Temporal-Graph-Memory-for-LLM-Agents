from src.memory.graph_interface import GraphMemoryInterface


def get_events(
    graph_interface: GraphMemoryInterface,
    actor1: str,
    actor2: str,
    start_date: str,
    end_date: str,
):
    """
    Retrieve real events from the temporal graph through the shared interface.
    """

    results = graph_interface.get_events(
        actor1=actor1,
        actor2=actor2,
        start_date=start_date,
        end_date=end_date,
    )

    return results