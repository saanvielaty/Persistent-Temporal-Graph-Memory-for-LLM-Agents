import pickle
import pandas as pd

from src.memory.actor_edge_memory import BaselineGDELTGraphMemory


INPUT_CSV = "gdelt_embedding_ready.csv"
OUTPUT_SNAPSHOT = "actor_edge_graph.pkl"


def main():
    print("Loading dataset...")
    df = pd.read_csv(INPUT_CSV)

    df["Day_Clean"] = (
        df["Day"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    df["YearMonth_Group"] = (
        pd.to_datetime(
            df["Day_Clean"],
            format="mixed"
        )
        .dt.to_period("M")
    )

    df = df.sort_values(
        by=["YearMonth_Group", "Day_Clean"]
    ).reset_index(drop=True)

    print(f"Loaded {len(df)} events")

    graph_memory = BaselineGDELTGraphMemory()

    for time_period, batch_df in df.groupby(
        "YearMonth_Group",
        sort=False
    ):
        print(f"\nAdvancing memory to {time_period}")
        graph_memory.add_batch(batch_df)

    event_edges = sum(
        1
        for _, _, _, data in graph_memory.graph.edges(
            keys=True,
            data=True
        )
        if data.get("edge_type") == "EVENT"
    )

    affiliation_edges = sum(
        1
        for _, _, _, data in graph_memory.graph.edges(
            keys=True,
            data=True
        )
        if data.get("edge_type") == "AFFILIATED_WITH"
    )

    print("\nGraph summary:")
    print({
        "nodes": graph_memory.graph.number_of_nodes(),
        "total_edges": graph_memory.graph.number_of_edges(),
        "event_edges": event_edges,
        "affiliation_edges": affiliation_edges,
        "events_ingested": graph_memory.total_events_ingested,
    })

    with open(OUTPUT_SNAPSHOT, "wb") as f:
        pickle.dump(graph_memory, f)

    print(f"\nSaved snapshot: {OUTPUT_SNAPSHOT}")


if __name__ == "__main__":
    main()