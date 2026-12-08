import pandas as pd

from src.memory.event_node_memory import prepare_events
from src.memory.vector_memory import (
    TemporalGDELTVectorMemory,
    generate_embedding_text,
)

INPUT_CSV = "gdelt_embedding_ready.csv"
OUTPUT_DIR = "vector_memory"
MONTHS_PER_BATCH = 6


def main():
    print("Loading dataset...")
    raw = pd.read_csv(INPUT_CSV, low_memory=False)

    # Same cleaning/scope as the graph builds, so all backends see the same events
    df = prepare_events(raw)
    df["EmbeddingText"] = df.apply(generate_embedding_text, axis=1)
    print(f"Prepared {len(df):,} events ({df['day'].min()} to {df['day'].max()})")

    memory = TemporalGDELTVectorMemory()

    df["_period"] = pd.to_datetime(df["day"]).dt.to_period("M").apply(
        lambda p: p.ordinal // MONTHS_PER_BATCH
    )

    for _, batch in df.groupby("_period", sort=True):
        memory.add_batch(batch.drop(columns="_period"))

    memory.save(OUTPUT_DIR)
    print(f"\nSaved vector memory to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()