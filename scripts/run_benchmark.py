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
    # CATEGORY 1: BASIC RETRIEVAL
    (1, 'Basic Retrieval', 'Easy',
     'What happened between the US and Canada on January 1, 2022? Identify all bilateral events recorded for that date.'),
    (2, 'Basic Retrieval', 'Easy',
     'What event occurred between the US and China on February 9, 2023?'),
    (3, 'Basic Retrieval', 'Easy',
     'What event occurred between the US and Canada on November 1, 2023?'),
    (4, 'Basic Retrieval', 'Easy',
     'What was the interaction type of the US-China event recorded on April 1, 2024 involving economic cooperation?'),
    (5, 'Basic Retrieval', 'Medium',
     'Find an event where China expressed intent to settle a dispute with the US. Report its date, event ID, and action.'),
    (6, 'Basic Retrieval', 'Medium',
     'Find an event where China criticized or denounced the US. Report its date, event ID, and action.'),
    (7, 'Basic Retrieval', 'Medium',
     'Find a US-Canada Verbal Cooperation event from 2023 and report its event ID, date, and action.'),
    (8, 'Basic Retrieval', 'Medium',
     'Find a US-China event with the United States as the source actor and China as the target actor. Report its action, date, and event ID.'),
    (9, 'Basic Retrieval', 'Difficult',
     'Find two distinct US-China events recorded on the same date that have different interaction types. Report both event IDs, dates, and interaction types.'),
    (10, 'Basic Retrieval', 'Difficult',
     'Find one positive-Goldstein and one negative-Goldstein US-Canada event from 2024. Report the date, event ID, Goldstein score, and action of each.'),
    (11, 'Basic Retrieval', 'Difficult',
     'Find a US-China event involving a named subnational actor. Report the source actor, target actor, event ID, date, and the country associated with the subnational actor.'),
    (12, 'Basic Retrieval', 'Difficult',
     'Find all distinct US-China events in 2023 with CAMEO event codes 162 (Reduce relations) or 163 (Break diplomatic relations). Report their dates, event IDs, and event codes.'),

    # CATEGORY 2: TEMPORAL RETRIEVAL
    (13, 'Temporal Retrieval', 'Easy',
     'What is the most recent US-Canada event recorded strictly before June 15, 2023? Report its date, event ID, and action.'),
    (14, 'Temporal Retrieval', 'Easy',
     'Which US-China events were recorded on April 1, 2024? Report their event IDs, actions, and interaction types.'),
    (15, 'Temporal Retrieval', 'Easy',
     'What US-Canada events occurred between January 1, 2022 and January 7, 2022, inclusive? Report their dates and event IDs.'),
    (16, 'Temporal Retrieval', 'Easy',
     'What is the earliest recorded US-China event in 2023? Give its date, event ID, and action.'),
    (17, 'Temporal Retrieval', 'Medium',
     'What was the average Goldstein Scale score for US-China events during December 2024?'),
    (18, 'Temporal Retrieval', 'Medium',
     'What was the latest US-China Material Conflict event recorded on or before September 30, 2023? Report its date, event ID, and action.'),
    (19, 'Temporal Retrieval', 'Medium',
     'List the dates and event IDs of all US-Canada Verbal Cooperation events recorded from July 1, 2023 through September 30, 2023, inclusive.'),
    (20, 'Temporal Retrieval', 'Medium',
     'What was the first US-China event recorded strictly after February 9, 2023? Provide its date, event ID, and action.'),
    (21, 'Temporal Retrieval', 'Difficult',
     'What were the five most recent distinct US-China events recorded during Q1 2023 (January 1 through March 31)? Order them from latest to earliest and report each date, event ID, and action.'),
    (22, 'Temporal Retrieval', 'Difficult',
     'Identify the most recent US-Canada Material Conflict event recorded before January 1, 2024 and the earliest US-Canada Material Cooperation event recorded on or after January 1, 2024. Report both dates and event IDs, and calculate the number of calendar days between them.'),
    (23, 'Temporal Retrieval', 'Difficult',
     'Which calendar dates in 2023 had at least one event in both the US-China and US-Canada dyads? Report the earliest three shared dates and the number of events for each dyad on each date.'),
    (24, 'Temporal Retrieval', 'Difficult',
     'For US-China in 2024, identify the earliest and latest Verbal Conflict events. Report their dates and event IDs, and calculate the number of calendar days between them.'),

    # CATEGORY 3: TEMPORAL / TREND REASONING
    (25, 'Temporal / Trend Reasoning', 'Easy',
     'Did the US-China relationship improve or worsen from Q1 to Q3 2023 based on the change in quarterly mean Goldstein scores? Report both means and the direction of change.'),
    (26, 'Temporal / Trend Reasoning', 'Easy',
     'Did the US-Canada relationship improve or worsen from Q1 to Q3 2023 based on the change in quarterly mean Goldstein scores? Report both means and the direction of change.'),
    (27, 'Temporal / Trend Reasoning', 'Easy',
     'Was the mean US-China Goldstein score higher in January 2023 or December 2023? Report both monthly means.'),
    (28, 'Temporal / Trend Reasoning', 'Easy',
     'Was the US-Canada relationship more cooperative in 2022 or 2024 based on the annual mean Goldstein score? Report both annual means.'),
    (29, 'Temporal / Trend Reasoning', 'Medium',
     'How did the US-China monthly mean Goldstein score change from January to February to March 2023? Report all three monthly means and the direction of each consecutive change.'),
    (30, 'Temporal / Trend Reasoning', 'Medium',
     'Did the US-Canada quarterly mean Goldstein score change sign during 2024? Report the mean Goldstein score for each quarter and identify any quarters with a different sign from the preceding quarter.'),
    (31, 'Temporal / Trend Reasoning', 'Medium',
     'Which dyad had the greater absolute change in annual mean Goldstein score between 2022 and 2024: US-China or US-Canada? Report both dyads annual means and absolute changes.'),
    (32, 'Temporal / Trend Reasoning', 'Medium',
     'Did the percentage of Material Conflict events among all US-China events increase or decrease from Q1 to Q3 2023? Report the event counts, total event counts, and percentages for both quarters.'),
    (33, 'Temporal / Trend Reasoning', 'Difficult',
     'Measure the volatility of the US-China relationship during 2023 using the population variance (ddof=0) of the 12 monthly mean Goldstein scores. Report the monthly means and the resulting variance.'),
    (34, 'Temporal / Trend Reasoning', 'Difficult',
     'For US-China from 2022 through 2024, which pair of consecutive quarters had the largest absolute change in quarterly mean Goldstein score? Report both quarterly means and the absolute difference.'),
    (35, 'Temporal / Trend Reasoning', 'Difficult',
     'For each dyad, did the mean Goldstein score improve or worsen from the first half of 2023 (January-June) to the second half (July-December)? Report both means and compare the directions of change.'),
    (36, 'Temporal / Trend Reasoning', 'Difficult',
     'What was the longest sequence of consecutive calendar months from 2022 through 2024 in which the US-China monthly mean Goldstein score increased every month compared with the preceding month? Report the start and end months, sequence length, and monthly means. Only months with at least one event should be included.'),

    # CATEGORY 4: VOLATILITY
    (37, 'Volatility', 'Easy',
     'What was the population variance (ddof=0) of event-level Goldstein scores for US-China events in January 2023?'),
    (38, 'Volatility', 'Easy',
     'What was the population variance (ddof=0) of event-level Goldstein scores for US-Canada events in January 2024?'),
    (39, 'Volatility', 'Easy',
     'Was the population variance of event-level US-China Goldstein scores higher in January or February 2023? Report both variances.'),
    (40, 'Volatility', 'Easy',
     'How many months in 2023 had at least five US-Canada events and therefore qualified for the monthly volatility analysis?'),
    (41, 'Volatility', 'Medium',
     'Which dyad had the higher population variance of event-level Goldstein scores across the entire 2022-2024 study period? Report both variances.'),
    (42, 'Volatility', 'Medium',
     'Was US-China more volatile in 2022 or 2023, using the population variance (ddof=0) of monthly mean Goldstein scores within each year? Report both variances.'),
    (43, 'Volatility', 'Medium',
     'Which dyad had the higher population variance of event-level Goldstein scores in June 2023? Include only dyads with at least five events that month, and report the event counts and variances.'),
    (44, 'Volatility', 'Medium',
     'Which quarter of 2024 had the highest population variance of US-Canada monthly mean Goldstein scores? Calculate the variance using the monthly means within each quarter and report the result for all four quarters.'),
    (45, 'Volatility', 'Difficult',
     'Did the volatility ranking between US-China and US-Canada remain the same every year from 2022 through 2024, or did it change? Compare the population variance of event-level Goldstein scores for both dyads separately in each year.'),
    (46, 'Volatility', 'Difficult',
     'What was the most volatile US-Canada month from 2022 through 2024, considering only months with at least five events? Use the population variance of event-level Goldstein scores and report the month, event count, and variance.'),
    (47, 'Volatility', 'Difficult',
     'What were the three most volatile qualifying months for each dyad from 2022 through 2024? Use the population variance of event-level Goldstein scores, include only months with at least five events, and report each months event count and variance.'),
    (48, 'Volatility', 'Difficult',
     'During 2023, was there a quarter in which the US-China quarterly mean Goldstein score increased while the population variance of event-level Goldstein scores also increased compared with the previous quarter? Identify the first such consecutive-quarter shift and report both measures for both quarters.'),

    # CATEGORY 5: AGGREGATION
    (49, 'Aggregation', 'Easy',
     'How many Material Conflict events occurred between the US and China in 2023?'),
    (50, 'Aggregation', 'Easy',
     'Which interaction type occurred most frequently in the US-China relationship across the entire 2022-2024 study period? Report its event count and percentage of all US-China events.'),
    (51, 'Aggregation', 'Easy',
     'How many US-Canada events were recorded in 2022?'),
    (52, 'Aggregation', 'Easy',
     'How many US-China events were recorded in 2024?'),
    (53, 'Aggregation', 'Medium',
     'What percentage of US-China events in 2023 were classified as Material Conflict? Report the Material Conflict count, total event count, and percentage.'),
    (54, 'Aggregation', 'Medium',
     'How many US-Canada events in Q2 2024 had positive, exactly zero, and negative Goldstein scores? Report all three counts.'),
    (55, 'Aggregation', 'Medium',
     'Which CAMEO root action category (the first two digits of the CAMEO event code) was most frequent for US-China events in 2023? Report the root action code, its event count, and its description.'),
    (56, 'Aggregation', 'Medium',
     'Were there more US-Canada Verbal Cooperation events in 2022 or 2024, and by how many events? Report both annual counts and the difference.'),
    (57, 'Aggregation', 'Difficult',
     'For US-China in 2023, count events by quarter and interaction type. Report the full quarter-by-interaction-type breakdown and identify the quarter-type combination with the largest count.'),
    (58, 'Aggregation', 'Difficult',
     'For each dyad (US-China and US-Canada) in each year from 2022 through 2024, report the total event count, average Goldstein score, number of conflict events, and percentage of conflict events. Define conflict as Verbal Conflict plus Material Conflict, and calculate the percentage using all events in that dyad-year as the denominator.'),
    (59, 'Aggregation', 'Difficult',
     'Among 2024 months with at least ten US-China events, which month had the highest percentage of Material Conflict events? Report the month, Material Conflict count, total event count, and percentage.'),
    (60, 'Aggregation', 'Difficult',
     'Across 2022-2024, which year had the largest absolute difference between the US-China and US-Canada Material Conflict event percentages? For each year, report both dyads Material Conflict counts, total event counts, percentages, and the absolute percentage-point gap.'),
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
