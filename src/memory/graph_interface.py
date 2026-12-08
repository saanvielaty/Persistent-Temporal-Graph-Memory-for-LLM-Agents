from typing import Any, Optional

from src.memory.event_node_memory import EventNodeTemporalGraphMemory
from src.memory.actor_edge_adapter import ActorEdgeAdapter


class GraphMemoryInterface:
    """
    Shared adapter between the LangGraph agent/tools and
    the underlying memory backend.
    """

    def __init__(self, graph_memory: Any):
        self.graph_memory = graph_memory

    @classmethod
    def from_event_node_snapshot(cls, path: str):
        memory = EventNodeTemporalGraphMemory.load(path)
        return cls(memory)

    @classmethod
    def from_actor_edge_snapshot(cls, path: str):
        memory = ActorEdgeAdapter.load(path)
        return cls(memory)

    @classmethod
    def from_vector_snapshot(cls, path: str, retrieval_k=200):
        # Imported lazily so faiss/sentence-transformers are only needed
        # when the vector backend is actually used.
        from src.memory.vector_adapter import VectorMemoryAdapter

        memory = VectorMemoryAdapter.load(path, retrieval_k=retrieval_k)
        return cls(memory)

    def get_events(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        quad_class: Optional[str] = None,
        bidirectional: bool = True,
        limit: int = 100,
        offset: int = 0,
    ):
        return self.graph_memory.retrieve_events(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
            quad_class=quad_class,
            bidirectional=bidirectional,
            limit=limit,
            offset=offset,
        )

    def get_metrics(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
    ):
        return self.graph_memory.retrieve_metrics(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
        )

    def get_event_details(self, event_id: int):
        return self.graph_memory.event_details(event_id)