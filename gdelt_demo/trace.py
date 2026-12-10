"""Non-invasive observation of the existing retrieval algorithms.

Each run loads its own memory. Wrappers call the original methods exactly once,
record their actual results, and return the originals unchanged.
"""
from dataclasses import dataclass
from functools import wraps
from threading import RLock
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.memory.graph_interface import GraphMemoryInterface
from src.memory.event_node_memory import country_code, day_iso

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = {
    "actor_edge": ROOT / "actor_edge_graph.pkl",
    "event_node": ROOT / "temporal_graph_memory.json",
    "vector": ROOT / "vector_memory",
}
LABELS = {
    "vector": "Vector · FAISS",
    "actor_edge": "Graph · events as edges",
    "event_node": "Graph · events as nodes",
}
METHODS = {
    "vector": "FAISS top-k → country/date/class filters",
    "actor_edge": "Resolve actors + affiliates → outgoing event edges → filters",
    "event_node": "Intersect date and dyad indexes → event-node filters",
}


@dataclass
class Search:
    args: dict
    matches: pd.DataFrame
    seconds: float
    candidates: pd.DataFrame | None = None
    query_text: str | None = None
    query_vector: np.ndarray | None = None


def load_interface(backend, k=200):
    path = str(SNAPSHOTS[backend])
    if backend == "actor_edge":
        return GraphMemoryInterface.from_actor_edge_snapshot(path)
    if backend == "event_node":
        return GraphMemoryInterface.from_event_node_snapshot(path)
    if backend == "vector":
        return GraphMemoryInterface.from_vector_snapshot(path, retrieval_k=k)
    raise ValueError(backend)


class Trace:
    def __init__(self, backend, interface):
        self.backend = backend
        self.interface = interface
        self._guard_scope()
        self.searches = []
        self.lock = RLock()
        adapter = interface.graph_memory
        self.memory = adapter.memory if backend == "vector" else (
            adapter.graph_memory if backend == "actor_edge" else adapter
        )
        if backend == "vector":
            self._instrument_vector(adapter)
        else:
            self._instrument_graph()

    def _guard_scope(self):
        # Demo-only consistent scope validation. Original backends are untouched.
        def guard(original):
            @wraps(original)
            def checked(*args, **kwargs):
                fields = self._args(original, args, kwargs)
                a, b = country_code(fields["actor1"]), country_code(fields["actor2"])
                if frozenset((a,b)) not in (frozenset(("USA","CAN")), frozenset(("USA","CHN"))):
                    raise ValueError("Dataset covers USA–CAN and USA–CHN only.")
                start, end = day_iso(fields["start_date"]), day_iso(fields["end_date"])
                if start > end:
                    raise ValueError("Start date must precede or equal end date.")
                if start < "2022-01-01" or end > "2024-12-31":
                    raise ValueError("Dataset scope is 2022–2024; narrow the requested window.")
                fields.update(actor1=a, actor2=b, start_date=start, end_date=end)
                return original(**fields)
            return checked
        self.interface.get_events = guard(self.interface.get_events)
        self.interface.get_metrics = guard(self.interface.get_metrics)

    @staticmethod
    def _args(fn, args, kwargs):
        from inspect import signature
        bound = signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)

    def _instrument_graph(self):
        original = self.memory.get_events_in_window

        @wraps(original)
        def observed(*args, **kwargs):
            with self.lock:
                t = perf_counter()
                result = original(*args, **kwargs)
                duration = perf_counter() - t
                self.searches.append(Search(self._args(original, args, kwargs),
                                            result.copy(), duration))
                return result

        self.memory.get_events_in_window = observed

    def _instrument_vector(self, adapter):
        original_search = adapter._search
        original_retrieve = self.memory.retrieve
        original_encode = self.memory._encode
        capture = {}

        @wraps(original_encode)
        def encode(texts, *args, **kwargs):
            result = original_encode(texts, *args, **kwargs)
            if len(texts) == 1:
                capture["query_vector"] = result[0].copy()
            return result

        @wraps(original_retrieve)
        def retrieve(query, *args, **kwargs):
            capture["query_text"] = query
            result = original_retrieve(query, *args, **kwargs)
            capture["candidates"] = result.copy()
            return result

        @wraps(original_search)
        def search(*args, **kwargs):
            # ToolNode can call several tools in parallel. Serialize only the
            # retrievals within this run so candidate/query attribution is exact.
            with self.lock:
                capture.clear()
                t = perf_counter()
                result = original_search(*args, **kwargs)
                duration = perf_counter() - t
                self.searches.append(Search(
                    self._args(original_search, args, kwargs), result.copy(),
                    duration, capture.get("candidates"), capture.get("query_text"),
                    capture.get("query_vector"),
                ))
                return result

        self.memory._encode = encode
        self.memory.retrieve = retrieve
        adapter._search = search

    def inventory(self):
        if self.backend == "vector":
            return {"Stored vectors": self.memory.index.ntotal,
                    "Embedding dimensions": self.memory.index.d}
        graph = self.memory.graph
        counts = {"Graph nodes": graph.number_of_nodes(),
                  "Graph edges": graph.number_of_edges()}
        if self.backend == "actor_edge":
            counts["Event edges"] = sum(
                d.get("edge_type") == "EVENT" for _, _, d in graph.edges(data=True)
            )
        else:
            counts["Event nodes"] = len(self.memory.event_id_to_node)
        return counts
