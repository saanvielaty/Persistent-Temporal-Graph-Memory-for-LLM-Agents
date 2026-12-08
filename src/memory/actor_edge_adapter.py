import pickle
from typing import Optional

import pandas as pd

from src.memory.actor_edge_memory import BaselineGDELTGraphMemory


class ActorEdgeAdapter:
    """
    Adapter that normalizes the actor/edge graph backend to the same
    interface used by the event-node backend.
    """

    def __init__(self, graph_memory: BaselineGDELTGraphMemory):
        self.graph_memory = graph_memory

    @classmethod
    def load(cls, path: str):
        with open(path, "rb") as f:
            graph_memory = pickle.load(f)

        return cls(graph_memory)

    def retrieve_events(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        bidirectional: bool = True,
        quad_class: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict:
        events = self.graph_memory.get_events_in_window(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
            quad_class=quad_class,
            bidirectional=bidirectional,
        )

        total_events = len(events)

        if events.empty:
            event_records = []
        else:
            sliced = events.iloc[offset:offset + limit]
            event_records = sliced.where(
                pd.notnull(sliced),
                None
            ).to_dict(orient="records")

        next_offset = (
            offset + limit
            if offset + limit < total_events
            else None
        )

        return {
            "actor1": actor1,
            "actor2": actor2,
            "start_date": start_date,
            "end_date": end_date,
            "bidirectional": bidirectional,
            "quad_class": quad_class,
            "total_events": total_events,
            "returned_events": len(event_records),
            "offset": offset,
            "limit": limit,
            "next_offset": next_offset,
            "events": event_records,
            "note": (
                "GDELT coded observations in the selected subset; "
                "zero results do not establish absence of real-world events."
            ),
        }

    def retrieve_metrics(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        bidirectional: bool = True,
    ) -> dict:
        events = self.graph_memory.get_events_in_window(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
            bidirectional=bidirectional,
        )

        if events.empty:
            return {
                "actor1": actor1,
                "actor2": actor2,
                "start_date": start_date,
                "end_date": end_date,
                "event_count": 0,
                "mean_goldstein": None,
                "goldstein_variance": None,
                "goldstein_volatility_std": None,
                "mean_avg_tone": None,
                "quad_class_counts": {},
                "bidirectional": bidirectional,
                "note": (
                    "Event-level signals, not ground-truth "
                    "diplomatic relationship labels."
                ),
            }

        goldstein = pd.to_numeric(
            events["goldstein_scale"],
            errors="coerce",
        ).dropna()

        tones = pd.to_numeric(
            events["avg_tone"],
            errors="coerce",
        ).dropna()

        quad_counts = (
            events["quad_class"]
            .dropna()
            .astype(int)
            .astype(str)
            .value_counts()
            .to_dict()
        )

        return {
            "actor1": actor1,
            "actor2": actor2,
            "start_date": start_date,
            "end_date": end_date,
            "event_count": len(events),
            "mean_goldstein": (
                float(goldstein.mean())
                if len(goldstein)
                else None
            ),
            "goldstein_variance": (
                float(goldstein.var(ddof=0))
                if len(goldstein)
                else None
            ),
            "goldstein_volatility_std": (
                float(goldstein.std(ddof=0))
                if len(goldstein)
                else None
            ),
            "mean_avg_tone": (
                float(tones.mean())
                if len(tones)
                else None
            ),
            "quad_class_counts": {
                str(k): int(v)
                for k, v in quad_counts.items()
            },
            "bidirectional": bidirectional,
            "note": (
                "Event-level signals, not ground-truth "
                "diplomatic relationship labels."
            ),
        }

    def event_details(self, event_id: int):
        for u, v, key, data in self.graph_memory.graph.edges(
            keys=True,
            data=True,
        ):
            if int(data.get("global_event_id", key)) == int(event_id):
                return {
                    "global_event_id": int(
                        data.get("global_event_id", key)
                    ),
                    "day": data.get("day"),
                    "actor1_id": u,
                    "actor2_id": v,
                    **data,
                }

        return None