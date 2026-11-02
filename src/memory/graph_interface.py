from typing import Any, Optional


class GraphMemoryInterface:
    """
    Adapter between the LangGraph agent tools and the temporal graph memory.

    The backend is expected to provide the same query methods implemented
    in GraphMem.ipynb, such as get_events_in_window().
    """

    def __init__(self, graph_memory: Any):
        self.graph_memory = graph_memory

    def get_events(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        quad_class: Optional[str] = None,
    ):
        return self.graph_memory.get_events_in_window(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
            quad_class=quad_class,
            bidirectional=True,
        )