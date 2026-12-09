"""Compare event-node and actor-edge graph efficiency (no LLM, no API calls).

Put this file in scripts/ and run from the repo root:
    python -m scripts.benchmark_efficiency_v2
"""
import argparse
import contextlib
import copy
import io
import json
import pickle
import statistics
import time

import pandas as pd

from src.memory.actor_edge_adapter import ActorEdgeAdapter
from src.memory.actor_edge_memory import BaselineGDELTGraphMemory
from src.memory.event_node_memory import EventNodeTemporalGraphMemory, prepare_events

CSV_PATH = "gdelt_embedding_ready.csv"

# (label, start, end, quad_class)
WINDOWS = [
    ("1 day", "2023-11-20", "2023-11-20", None),
    ("1 month", "2023-03-01", "2023-03-31", None),
    ("1 quarter", "2023-04-01", "2023-06-30", None),
    ("1 year", "2023-01-01", "2023-12-31", None),
    ("3 years", "2022-01-01", "2024-12-31", None),
    ("1 year, quad 4", "2023-01-01", "2023-12-31", "4"),
]


def build_event_node(df):
    memory = EventNodeTemporalGraphMemory(include_subnational=False)
    for _, batch in df.groupby(df["day"].str[:7], sort=True):
        memory.add_batch(batch)
    return memory


def build_actor_edge(df):
    memory = BaselineGDELTGraphMemory()
    for _, batch in df.groupby(df["day"].str[:7], sort=True):
        memory.add_batch(batch)
    return memory


def compare_times(event_fn, actor_fn, repeats):
    """Median ms for each, alternating which graph goes first."""
    fns = {"event": event_fn, "actor": actor_fn}
    times = {"event": [], "actor": []}
    with contextlib.redirect_stdout(io.StringIO()):
        for fn in fns.values():
            fn()  # warm-up
        for i in range(repeats):
            for name in (("event", "actor") if i % 2 == 0 else ("actor", "event")):
                start = time.perf_counter()
                fns[name]()
                times[name].append((time.perf_counter() - start) * 1000)
    return statistics.median(times["event"]), statistics.median(times["actor"])


def all_events(memory, partner, start, end, quad):
    events, offset = [], 0
    while offset is not None:
        page = memory.retrieve_events("USA", partner, start, end,
                                      quad_class=quad, limit=100, offset=offset)
        events += page["events"]
        offset = page["next_offset"]
    return events


def event_records(graph):
    """Attribute dicts that hold event data, for either graph design."""
    nodes = [d for _, d in graph.nodes(data=True) if "global_event_id" in d]
    edges = [d for *_, d in graph.edges(data=True) if "global_event_id" in d]
    return nodes or edges


def stripped_graph(graph, shared):
    """Copy of the graph whose event records keep only the shared fields."""
    graph = copy.deepcopy(graph)
    for record in event_records(graph):
        for key in list(record):
            if key not in shared:
                del record[key]
    return graph


def normalise(field, value):
    text = str(value).strip().lower()
    return text.lstrip("0") if field.endswith("code") else text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--build-repeats", type=int, default=6)
    args = parser.parse_args()

    # Same cleaned input for both, prepared before any timing
    df = prepare_events(pd.read_csv(CSV_PATH, low_memory=False))
    summary = []

    def add(measure, pair):
        summary.append((measure, *pair))

    add("Build time (ms)", compare_times(
        lambda: build_event_node(df), lambda: build_actor_edge(df), args.build_repeats))

    with contextlib.redirect_stdout(io.StringIO()):
        event = build_event_node(df)
        actor_memory = build_actor_edge(df)
    actor = ActorEdgeAdapter(actor_memory)

    # Same format (pickle) for both
    blobs = pickle.dumps(event), pickle.dumps(actor_memory)
    add("Saved size, as built (KB)", [len(b) / 1024 for b in blobs])
    add("Load time, as built (ms)", compare_times(
        lambda: pickle.loads(blobs[0]), lambda: pickle.loads(blobs[1]), args.repeats))

    stored = [set().union(*event_records(g)) for g in (event.graph, actor_memory.graph)]
    shared_stored = stored[0] & stored[1]
    add("Graph size, shared fields only (KB)", [
        len(pickle.dumps(stripped_graph(g, shared_stored))) / 1024
        for g in (event.graph, actor_memory.graph)])

    rows, differing = [], set()
    for partner in ("CHN", "CAN"):
        for label, start, end, quad in WINDOWS:
            query = ("USA", partner, start, end)
            e_all = all_events(event, partner, start, end, quad)
            a_all = all_events(actor, partner, start, end, quad)
            same = [x["global_event_id"] for x in e_all] == [x["global_event_id"] for x in a_all]
            shared = sorted(set(e_all[0]) & set(a_all[0])) if e_all and a_all else []
            if same:
                for e, a in zip(e_all, a_all):
                    differing.update(k for k in shared
                                     if normalise(k, e[k]) != normalise(k, a[k]))

            row = {"dyad": partner, "window": label, "matches": len(e_all),
                   "same_ids_and_order": same}
            row["event_page_ms"], row["actor_page_ms"] = compare_times(
                lambda: event.retrieve_events(*query, quad_class=quad, limit=100),
                lambda: actor.retrieve_events(*query, quad_class=quad, limit=100),
                args.repeats)
            row["event_all_ms"], row["actor_all_ms"] = compare_times(
                lambda: all_events(event, partner, start, end, quad),
                lambda: all_events(actor, partner, start, end, quad),
                max(4, args.repeats // 5))
            if quad is None:
                row["event_metrics_ms"], row["actor_metrics_ms"] = compare_times(
                    lambda: event.retrieve_metrics(*query),
                    lambda: actor.retrieve_metrics(*query), args.repeats)
            for name, events in (("event", e_all), ("actor", a_all)):
                row[f"{name}_chars"] = len(json.dumps(
                    [{k: x[k] for k in shared} for x in events], default=str))
            rows.append(row)

    detail = pd.DataFrame(rows)
    for title, suffix in (("get_events first page, mean of medians (ms)", "page_ms"),
                          ("get_events all pages, mean of medians (ms)", "all_ms"),
                          ("get_metrics, mean of medians (ms)", "metrics_ms"),
                          ("Characters, all matches, shared fields", "chars")):
        add(title, (detail[f"event_{suffix}"].mean(), detail[f"actor_{suffix}"].mean()))

    table = pd.DataFrame(summary, columns=["measure", "event_node", "actor_edge"])
    pd.set_option("display.width", 200)
    print("\nSUMMARY (lower is better)")
    print(table.round(2).to_string(index=False))
    print("\nSame IDs in same order on every query:",
          bool(detail["same_ids_and_order"].all()))
    print("Shared returned fields with differing values:", sorted(differing) or "none")
    print("Stored only by event-node:", sorted(stored[0] - stored[1]))
    print("Stored only by actor-edge:", sorted(stored[1] - stored[0]))

    table.to_csv("efficiency_summary_v2.csv", index=False)
    detail.to_csv("efficiency_by_query_v2.csv", index=False)


if __name__ == "__main__":
    main()