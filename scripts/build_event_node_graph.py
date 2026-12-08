import re
from datetime import datetime

import pandas as pd

#from temporal_graph_memory import EventNodeTemporalGraphMemory
from src.memory.event_node_memory import EventNodeTemporalGraphMemory

CSV_PATH = "gdelt_embedding_ready.csv"

ALLOWED_COUNTRIES = {"USA", "CAN", "CHN"}
ALLOWED_YEARS = {2022, 2023, 2024}
RESTRICT_TO_STUDY_DYADS = True


def day_iso(value):
    if pd.isna(value):
        raise ValueError("Missing Day")

    value = str(value).strip().removesuffix(".0")

    if re.fullmatch(r"\d{8}", value):
        return datetime.strptime(value, "%Y%m%d").date().isoformat()

    return pd.to_datetime(value, errors="raise").date().isoformat()


def cleaned_string(value):
    return "" if pd.isna(value) else str(value).strip()


def country_code(value):
    s = cleaned_string(value).upper()

    return {
        "US": "USA",
        "UNITED STATES": "USA",
        "UNITED STATES OF AMERICA": "USA",
        "CA": "CAN",
        "CANADA": "CAN",
        "CN": "CHN",
        "CHINA": "CHN",
    }.get(s, s)


def prepare_events(raw):
    required = {"GlobalEventID", "Day"}
    missing = required - set(raw.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = raw.copy()

    df["day"] = df["Day"].map(day_iso)
    df["event_id"] = pd.to_numeric(
        df["GlobalEventID"], errors="raise"
    ).astype("int64")

    for p in ("Actor1", "Actor2"):
        c = f"{p}CountryCode"
        affiliated = f"{p}_AffiliatedCountry"

        if c not in df and affiliated not in df:
            raise ValueError(f"Need {c} or {affiliated}")

        vals = df[c] if c in df else pd.Series("", index=df.index)

        if affiliated in df:
            vals = vals.where(
                vals.notna() & vals.astype(str).str.strip().ne(""),
                df[affiliated],
            )

        df[f"{p}_country"] = vals.map(country_code)

    scope = (
        df["day"].str[:4].astype(int).isin(ALLOWED_YEARS)
        & df["Actor1_country"].isin(ALLOWED_COUNTRIES)
        & df["Actor2_country"].isin(ALLOWED_COUNTRIES)
    )

    if RESTRICT_TO_STUDY_DYADS:
        scope &= (
            (
                df["Actor1_country"].eq("USA")
                & df["Actor2_country"].isin({"CAN", "CHN"})
            )
            |
            (
                df["Actor2_country"].eq("USA")
                & df["Actor1_country"].isin({"CAN", "CHN"})
            )
        )

    df = (
        df.loc[scope]
        .copy()
        .sort_values(["day", "event_id"], kind="stable")
    )

    df = df.drop_duplicates("event_id", keep="first")

    return df.reset_index(drop=True)


print("Loading dataset...")
raw_df = pd.read_csv(CSV_PATH, low_memory=False)

prepared_df = prepare_events(raw_df)

print(f"Prepared {len(prepared_df):,} events")
print(
    f"Date range: {prepared_df['day'].min()} "
    f"to {prepared_df['day'].max()}"
)

memory = EventNodeTemporalGraphMemory(include_subnational=False)

for month, batch in prepared_df.groupby(
    prepared_df["day"].str[:7],
    sort=True,
):
    added = memory.add_batch(batch)
    print(f"{month}: +{added:,} events")

assert memory.validate()

print("\nGraph summary:")
print(memory.summary())

snapshot = memory.save(
    "temporal_graph_memory.json"
)

print(f"\nSaved snapshot to: {snapshot}")

print("\nTest USA-CHN query:")
result = memory.retrieve_events(
    "USA",
    "CHN",
    "2023-01-01",
    "2023-03-31",
    limit=3,
)

print(result)
