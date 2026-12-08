import argparse
import csv
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from src.agent.workflow import build_graph


QUESTIONS = [
    # CATEGORY 1: BASIC EVENT RETRIEVAL
    (1, "Basic Event Retrieval", "Easy",
     "What events occurred between the US and Canada on January 1, 2022? Report the event IDs, source actors, target actors, and interaction types."),
    (2, "Basic Event Retrieval", "Easy",
     "What event or events occurred between the US and China on February 9, 2023? Report the action and event ID."),
    (3, "Basic Event Retrieval", "Easy",
     "What was the interaction type and Goldstein score of the US-Canada events recorded on November 1, 2023?"),
    (4, "Basic Event Retrieval", "Easy",
     "Find a US-China event recorded on April 1, 2024, classified as Material Cooperation. Report its event ID, action, and Goldstein score."),

    (5, "Basic Event Retrieval", "Medium",
     "Find a US-China event where China expressed an intention to cooperate with the United States. Report its date, event ID, action, and interaction type."),
    (6, "Basic Event Retrieval", "Medium",
     "Find a US-China event where China expressed disapproval of the United States. Report the source actor, target actor, date, and event ID."),
    (7, "Basic Event Retrieval", "Medium",
     "Find a US-Canada Verbal Cooperation event from 2023. Report its event ID, date, source actor, and action."),
    (8, "Basic Event Retrieval", "Medium",
     "Find a US-China event between January 1, 2022, and December 31, 2024, with the United States as the source actor and China as the target actor. Report its date, event ID, action, and Goldstein score."),

    (9, "Basic Event Retrieval", "Difficult",
     "Find two US-China events recorded on the same date that have different QuadClass interaction types. Report their event IDs, actions, and interaction types."),
    (10, "Basic Event Retrieval", "Difficult",
     "Find one US-Canada event with a positive Goldstein score and one with a negative Goldstein score from 2024. Report their dates, event IDs, actions, and scores."),
    (11, "Basic Event Retrieval", "Difficult",
     "Find a US-China event involving a named subnational or non-country actor. Report the actor's name, associated country code where available, source/target role, event ID, and date."),
    (12, "Basic Event Retrieval", "Difficult",
     "Find the five most recent distinct US-China events in 2023 classified as Material Conflict. Report their dates, event IDs, and actions, ordered from newest to oldest."),

    # CATEGORY 2: TEMPORAL RETRIEVAL
    (13, "Temporal Retrieval", "Easy",
     "What was the most recent US-Canada event recorded before June 15, 2023? Report its date, event ID, and action."),
    (14, "Temporal Retrieval", "Easy",
     "Which US-China events were recorded on April 1, 2024? Report their event IDs, actions, and interaction types."),
    (15, "Temporal Retrieval", "Easy",
     "What US-Canada events occurred between January 1 and January 7, 2022, inclusive? Report their dates and event IDs."),
    (16, "Temporal Retrieval", "Easy",
     "What was the earliest recorded US-China event in 2023? Report its date, event ID, and action."),

    (17, "Temporal Retrieval", "Medium",
     "What was the average Goldstein score for US-China events during December 2024? Also report the total number of events."),
    (18, "Temporal Retrieval", "Medium",
     "What was the latest US-China Material Conflict event recorded on or before September 30, 2023? Report its date, event ID, and action."),
    (19, "Temporal Retrieval", "Medium",
     "List the dates and event IDs of US-Canada Verbal Cooperation events between July 1 and September 30, 2023."),
    (20, "Temporal Retrieval", "Medium",
     "What was the first US-China event recorded strictly after February 9, 2023? Report its date, event ID, and action."),

    (21, "Temporal Retrieval", "Difficult",
     "Identify the five most recent distinct US-China events in Q1 2023, ordered from latest to earliest. Report the event ID, date, and interaction type of each."),
    (22, "Temporal Retrieval", "Difficult",
     "Identify the most recent US-Canada Material Conflict event before January 1, 2024, and the earliest US-Canada Material Cooperation event on or after January 1, 2024. Calculate the number of calendar days between them."),
    (23, "Temporal Retrieval", "Difficult",
     "Which dates in 2023 contained events for both the US-China and US-Canada dyads? Report the earliest three shared dates and the event count for each dyad on those dates."),
    (24, "Temporal Retrieval", "Difficult",
     "For US-China events in 2024, identify the first and last Verbal Conflict events. Report their dates, event IDs, and the number of calendar days between them."),

    # CATEGORY 3: TEMPORAL AND TREND REASONING
    (25, "Temporal / Trend Reasoning", "Easy",
     "Did the US-China relationship improve or worsen from Q1 to Q3 2023 based on the mean Goldstein score? Report both quarterly means and the difference."),
    (26, "Temporal / Trend Reasoning", "Easy",
     "Did the US-Canada relationship improve or worsen from Q1 to Q3 2023? Report both quarterly means and the difference."),
    (27, "Temporal / Trend Reasoning", "Easy",
     "Was the mean US-China Goldstein score higher in January 2023 or December 2023? Report both means and identify the higher month."),
    (28, "Temporal / Trend Reasoning", "Easy",
     "Was the US-Canada relationship more cooperative in 2022 or 2024 based on the annual mean Goldstein score? Report both annual means."),

    (29, "Temporal / Trend Reasoning", "Medium",
     "How did the US-China monthly mean Goldstein score change from January through March 2023? Report all three means and the month-to-month changes."),
    (30, "Temporal / Trend Reasoning", "Medium",
     "For US-Canada in 2024, which quarters had positive, zero, or negative mean Goldstein scores? Report the quarterly means."),
    (31, "Temporal / Trend Reasoning", "Medium",
     "For USA-CAN and USA-CHN separately, calculate the annual mean Goldstein score for 2022 and 2024. Then calculate the absolute change between those two years for each dyad and identify which dyad had the greater change."),
    (32, "Temporal / Trend Reasoning", "Medium",
     "Did the proportion of US-China Material Conflict events increase or decrease from Q1 to Q3 2023? Report the Material Conflict count, total event count, and percentage for both quarters."),

    (33, "Temporal / Trend Reasoning", "Difficult",
     "For US-China in 2023, identify the quarter with the highest and lowest mean Goldstein score. Calculate the difference and explain whether the quarterly relationship trend was consistently increasing, consistently decreasing, or fluctuating."),
    (34, "Temporal / Trend Reasoning", "Difficult",
     "For US-China between 2022 and 2024, which pair of consecutive quarters experienced the largest absolute change in mean Goldstein score? Report both quarterly means and the difference."),
    (35, "Temporal / Trend Reasoning", "Difficult",
     "For USA-CAN and USA-CHN separately, calculate the mean Goldstein score for January through June 2023 and July through December 2023. Report both means for each dyad, calculate the numerical change, and state whether each dyad improved or worsened."),
    (36, "Temporal / Trend Reasoning", "Difficult",
     "What was the longest sequence of consecutive months between 2022 and 2024 in which the US-China monthly mean Goldstein score increased every month? Report the starting month, ending month, number of consecutive increases, and monthly means."),

    # CATEGORY 4: VOLATILITY AND STATISTICAL REASONING
    # For all questions in this category, volatility means population variance
    # (ddof=0) of event-level Goldstein scores.
    (37, "Volatility and Statistical Reasoning", "Easy",
     "What was the population variance of event-level Goldstein scores for US-China events in January 2023? Report the event count and variance."),
    (38, "Volatility and Statistical Reasoning", "Easy",
     "What was the population variance of event-level Goldstein scores for US-Canada events in January 2024? Report the event count and variance."),
    (39, "Volatility and Statistical Reasoning", "Easy",
     "Was US-China event-level Goldstein variance higher in January or February 2023? Report both variances and the difference."),
    (40, "Volatility and Statistical Reasoning", "Easy",
     "How many months in 2023 had at least 15 US-Canada events? List the qualifying months and their event counts."),

    (41, "Volatility and Statistical Reasoning", "Medium",
     "Calculate the population variance of event-level Goldstein scores separately for USA-CAN and USA-CHN across the full 2022–2024 study period. Report both variances and identify which dyad has the higher variance."),
    (42, "Volatility and Statistical Reasoning", "Medium",
     "Was US-China more volatile in 2022 or 2023? Compare the annual population variances of event-level Goldstein scores."),
    (43, "Volatility and Statistical Reasoning", "Medium",
     "For June 2023, calculate the event-level Goldstein score variance separately for USA-CAN and USA-CHN. Report the variance and event count for each dyad, then identify which dyad has the higher variance."),
    (44, "Volatility and Statistical Reasoning", "Medium",
     "Which quarter of 2024 had the highest event-level Goldstein variance for US-Canada? Report the variance and event count for each quarter."),

    (45, "Volatility and Statistical Reasoning", "Difficult",
     "Did the volatility ranking between US-China and US-Canada remain the same every year from 2022 through 2024, or did it change? Report both dyads' annual variances and identify any ranking changes."),
    (46, "Volatility and Statistical Reasoning", "Difficult",
     "What was the most volatile month for US-Canada between 2022 and 2024, considering only months with at least 15 events? Report the month, event count, and variance."),
    (47, "Volatility and Statistical Reasoning", "Difficult",
     "What were the three most volatile qualifying months for each dyad between 2022 and 2024, using event-level Goldstein variance and a minimum of 15 events per month? Rank them from highest to lowest."),
    (48, "Volatility and Statistical Reasoning", "Difficult",
     "During 2023, was there a quarter in which the US-China mean Goldstein score increased while event-level Goldstein variance also increased compared with the previous quarter? Identify the first such change and report both metrics for the two quarters."),

    # CATEGORY 5: AGGREGATION AND STATISTICAL COMPARISON
    (49, "Aggregation and Statistical Comparison", "Easy",
     "How many Material Conflict events occurred between the US and China in 2023? Report the count and total number of US-China events."),
    (50, "Aggregation and Statistical Comparison", "Easy",
     "Which QuadClass interaction type occurred most frequently in the US-China relationship across the entire 2022-2024 dataset? Report the count for each interaction type."),
    (51, "Aggregation and Statistical Comparison", "Easy",
     "How many US-Canada events were recorded in 2022?"),
    (52, "Aggregation and Statistical Comparison", "Easy",
     "How many US-China events were recorded in 2024?"),

    (53, "Aggregation and Statistical Comparison", "Medium",
     "What percentage of US-China events in 2023 were classified as Material Conflict? Report the Material Conflict count, total event count, and percentage."),
    (54, "Aggregation and Statistical Comparison", "Medium",
     "How many US-Canada events in Q2 2024 belonged to each of the four QuadClass interaction types? Report the counts for Verbal Cooperation, Material Cooperation, Verbal Conflict, and Material Conflict."),
    (55, "Aggregation and Statistical Comparison", "Medium",
     "Which QuadClass interaction type was most frequent for US-China events in 2023? Report the count for each interaction type and identify the most frequent one."),
    (56, "Aggregation and Statistical Comparison", "Medium",
     "Were there more US-Canada Verbal Cooperation events in 2022 or 2024? Report both counts and the difference."),

    (57, "Aggregation and Statistical Comparison", "Difficult",
     "For US-China in 2023, count events by quarter and QuadClass interaction type. Which quarter and interaction-type combination had the largest count?"),
    (58, "Aggregation and Statistical Comparison", "Difficult",
     "For each dyad in each year from 2022 through 2024, report total event count, mean Goldstein score, number of conflict events, and percentage of conflict events. Define conflict as Verbal Conflict plus Material Conflict."),
    (59, "Aggregation and Statistical Comparison", "Difficult",
     "Among 2024 months with at least ten US-China events, which month had the highest percentage of Material Conflict events? Report the numerator, denominator, and percentage for the winning month."),
    (60, "Aggregation and Statistical Comparison", "Difficult",
     "Across 2022-2024, which year had the largest absolute difference between the US-China and US-Canada Material Conflict percentages? Report both percentages and the percentage-point gap for each year."),
]


def extract_text(content):
    """Convert an agent message's content into printable text."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        return "\n".join(parts)

    return str(content)


def main():
    parser = argparse.ArgumentParser(
        description="Run the 60-question temporal graph memory benchmark."
    )

    parser.add_argument(
        "--backend",
        required=True,
        choices=["event_node", "actor_edge", "vector"],
        help="Memory backend to evaluate.",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="Seconds to wait between benchmark questions.",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=1,
        help="First question number to run.",
    )

    parser.add_argument(
        "--end",
        type=int,
        default=60,
        help="Last question number to run.",
    )

    parser.add_argument(
        "--retrieval-k",
        default="200",
        help="Vector backend only: candidates fetched per query, or 'all'.",
    )

    args = parser.parse_args()

    if args.start < 1 or args.end > 60 or args.start > args.end:
        parser.error("--start and --end must define a range between 1 and 60.")

    load_dotenv(".env")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        parser.error("GEMINI_API_KEY was not found. Check your .env file.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
    )

    if args.retrieval_k.lower() == "all":
        retrieval_k = None
    else:
        try:
            retrieval_k = int(args.retrieval_k)
        except ValueError:
            parser.error("--retrieval-k must be a positive integer or 'all'.")
        if retrieval_k <= 0:
            parser.error("--retrieval-k must be a positive integer or 'all'.")

    if args.backend == "event_node":
        snapshot = "temporal_graph_memory.json"
        run_label = "event_node"
    elif args.backend == "actor_edge":
        snapshot = "actor_edge_graph.pkl"
        run_label = "actor_edge"
    else:
        snapshot = "vector_memory"
        run_label = f"vector_k{args.retrieval_k}"

    agent = build_graph(
        llm,
        backend=args.backend,
        snapshot_path=snapshot,
        retrieval_k=retrieval_k,
    )

    output_dir = Path("benchmark_results")
    output_dir.mkdir(exist_ok=True)

    jsonl_path = output_dir / f"{run_label}_results.jsonl"
    csv_path = output_dir / f"{run_label}_results.csv"

    selected_questions = [
        question for question in QUESTIONS
        if args.start <= question[0] <= args.end
    ]

    csv_exists = csv_path.exists()

    fieldnames = [
        "question_id",
        "category",
        "difficulty",
        "backend",
        "model",
        "question",
        "tool_calls",
        "final_answer",
        "status",
        "elapsed_seconds",
    ]

    with open(jsonl_path, "a", encoding="utf-8") as jsonl_file, \
            open(csv_path, "a", newline="", encoding="utf-8") as csv_file:

        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

        if not csv_exists or csv_path.stat().st_size == 0:
            writer.writeheader()

        for index, (question_id, category, difficulty, question) in enumerate(
            selected_questions
        ):
            print(f"\n[{run_label}] Question {question_id}/60")
            print(question)

            start_time = time.time()

            record = {
                "question_id": question_id,
                "category": category,
                "difficulty": difficulty,
                "backend": run_label,
                "model": "gemini-3.5-flash-lite",
                "question": question,
                "tool_calls": [],
                "final_answer": "",
                "status": "success",
                "elapsed_seconds": None,
            }

            try:
                result = agent.invoke({
                    "messages": [HumanMessage(content=question)]
                })

                tool_calls = []
                final_answer = ""

                for message in result["messages"]:
                    if message.type == "ai":
                        if getattr(message, "tool_calls", None):
                            for call in message.tool_calls:
                                tool_calls.append({
                                    "tool": call["name"],
                                    "arguments": call["args"],
                                })
                        else:
                            final_answer = extract_text(message.content)

                record["tool_calls"] = tool_calls
                record["final_answer"] = final_answer

            except Exception as error:
                record["status"] = "error"
                record["final_answer"] = str(error)

            record["elapsed_seconds"] = round(
                time.time() - start_time, 2
            )

            jsonl_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            jsonl_file.flush()

            csv_record = record.copy()
            csv_record["tool_calls"] = json.dumps(
                record["tool_calls"],
                ensure_ascii=False,
            )

            writer.writerow(csv_record)
            csv_file.flush()

            print("Status:", record["status"])
            print("Answer:", record["final_answer"][:500])

            if index < len(selected_questions) - 1:
                time.sleep(args.delay)

    print("\nBenchmark run complete.")
    print("JSONL:", jsonl_path)
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
