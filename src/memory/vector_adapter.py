import json
from typing import Optional

import pandas as pd

from src.memory.event_node_memory import country_code, day_iso
from src.memory.vector_memory import TemporalGDELTVectorMemory

QUAD_LABELS = {
    "1": "verbal cooperation",
    "2": "material cooperation",
    "3": "verbal conflict",
    "4": "material conflict",
}

# CSV column -> output field (same field names the graph backends return)
OUTPUT_FIELDS = {
    "event_id": "global_event_id",
    "day": "day",
    "Actor1_country": "actor1_country",
    "Actor2_country": "actor2_country",
    "Actor1Name": "actor1_name",
    "Actor2Name": "actor2_name",
    "EventDescription": "event_description",
    "EventRootDescription": "event_root_description",
    "QuadClass": "quad_class",
    "QuadClassDescription": "quad_class_description",
    "GoldsteinScale": "goldstein_scale",
    "AvgTone": "avg_tone",
    "NumMentions": "num_mentions",
    "faiss_similarity_score": "similarity_score",
}


class VectorMemoryAdapter:
    """
    Adapter that exposes the FAISS vector baseline through the same
    interface as the graph backends (retrieve_events / retrieve_metrics /
    event_details), so the same agent and tools can run on top of it.

    Retrieval is semantic: a query is built from the actors, dates and
    quad class, the top `retrieval_k` nearest events are fetched from
    FAISS, and only then are they filtered to the requested dyad/window.
    Unlike the graph, the vector store cannot index by date or dyad, so
    events that are not among the top-k candidates are missed.

    retrieval_k=None ranks every event in the index (exhaustive upper bound).
    """

    def __init__(
        self,
        memory: TemporalGDELTVectorMemory,
        retrieval_k: Optional[int] = 200,
    ):
        self.memory = memory
        self.retrieval_k = retrieval_k

    @classmethod
    def load(cls, path: str, retrieval_k: Optional[int] = 200):
        return cls(TemporalGDELTVectorMemory.load(path), retrieval_k=retrieval_k)

    # ---------- internal search ----------
    def _build_query(self, a, b, start, end, quad_class):
        text = (
            f"Date: {start} to {end}. "
            f"ActorCountryCode: {a}. TargetCountryCode: {b}."
        )
        if quad_class is not None:
            label = QUAD_LABELS.get(str(quad_class).lower(), str(quad_class))
            text += f" Interaction: {label}."
        return text

    def _search(self, actor1, actor2, start_date, end_date,
                bidirectional=True, quad_class=None) -> pd.DataFrame:
        a, b = country_code(actor1), country_code(actor2)
        start, end = day_iso(start_date), day_iso(end_date)

        if start > end:
            raise ValueError("start_date is after end_date")

        hits = self.memory.retrieve(
            self._build_query(a, b, start, end, quad_class),
            top_k=self.retrieval_k,
        )

        if hits.empty:
            return hits

        forward = hits["Actor1_country"].eq(a) & hits["Actor2_country"].eq(b)
        mask = forward
        if bidirectional:
            mask = forward | (
                hits["Actor1_country"].eq(b) & hits["Actor2_country"].eq(a)
            )

        mask &= hits["day"].between(start, end)

        if quad_class is not None:
            q = str(quad_class).lower()
            if q.isdigit():
                mask &= pd.to_numeric(hits["QuadClass"], errors="coerce").eq(int(q))
            else:
                mask &= hits["QuadClassDescription"].astype(str).str.lower().eq(q)

        return hits[mask].sort_values(["day", "event_id"]).reset_index(drop=True)

    def _retrieval_note(self, candidates):
        k = "all events" if self.retrieval_k is None else f"top {self.retrieval_k}"
        return (
            f"Vector backend: results are the events among the {k} semantic "
            "matches that fall in the requested window, so counts and metrics "
            "may be incomplete. Zero results do not establish absence of events."
        )

    # ---------- public interface (matches ActorEdgeAdapter) ----------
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
        events = self._search(
            actor1, actor2, start_date, end_date, bidirectional, quad_class
        )
        total = len(events)

        sliced = events.iloc[offset:offset + limit]
        cols = [c for c in OUTPUT_FIELDS if c in sliced.columns]
        records = json.loads(
            sliced[cols].rename(columns=OUTPUT_FIELDS).to_json(orient="records")
        )

        return {
            "actor1": country_code(actor1),
            "actor2": country_code(actor2),
            "start_date": day_iso(start_date),
            "end_date": day_iso(end_date),
            "bidirectional": bidirectional,
            "quad_class": quad_class,
            "total_events": total,
            "returned_events": len(records),
            "offset": offset,
            "limit": limit,
            "next_offset": offset + limit if offset + limit < total else None,
            "events": records,
            "retrieval_k": self.retrieval_k,
            "note": self._retrieval_note(total),
        }

    def retrieve_metrics(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        bidirectional: bool = True,
    ) -> dict:
        events = self._search(actor1, actor2, start_date, end_date, bidirectional)

        result = {
            "actor1": country_code(actor1),
            "actor2": country_code(actor2),
            "start_date": day_iso(start_date),
            "end_date": day_iso(end_date),
            "event_count": len(events),
            "mean_goldstein": None,
            "goldstein_variance": None,
            "goldstein_volatility_std": None,
            "mean_avg_tone": None,
            "quad_class_counts": {},
            "bidirectional": bidirectional,
            "retrieval_k": self.retrieval_k,
            "note": self._retrieval_note(len(events)),
        }

        if events.empty:
            return result

        goldstein = pd.to_numeric(events["GoldsteinScale"], errors="coerce").dropna()
        tones = pd.to_numeric(events["AvgTone"], errors="coerce").dropna()

        if len(goldstein):
            result["mean_goldstein"] = float(goldstein.mean())
            result["goldstein_variance"] = float(goldstein.var(ddof=0))
            result["goldstein_volatility_std"] = float(goldstein.std(ddof=0))
        if len(tones):
            result["mean_avg_tone"] = float(tones.mean())

        result["quad_class_counts"] = {
            str(int(k)): int(v)
            for k, v in pd.to_numeric(events["QuadClass"], errors="coerce")
            .dropna()
            .value_counts()
            .items()
        }
        return result

    def event_details(self, event_id: int):
        meta = self.memory.metadata
        match = meta[meta["event_id"].astype("int64") == int(event_id)]

        if match.empty:
            return None

        return json.loads(match.iloc[0].to_json())