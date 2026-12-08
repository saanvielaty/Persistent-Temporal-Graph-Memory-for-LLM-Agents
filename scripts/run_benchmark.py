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
    # BASIC RETRIEVAL
    (1, "Basic Retrieval", "Easy",
     "What happened between US and Canada on 2022-01-01?"),
    (2, "Basic Retrieval", "Easy",
     "What event occurred between the US and China on 2023-02-09?"),
    (3, "Basic Retrieval", "Easy",
     "What event occurred between the US and Canada on 2023-11-01?"),
    (4, "Basic Retrieval", "Easy",
     "What was the interaction type of the US-China event on 2024-04-01 involving economic cooperation?"),

    (5, "Basic Retrieval", "Medium",
     "Find an event where China expressed intent to settle a dispute with the US."),
    (6, "Basic Retrieval", "Medium",
     "Find an event where China criticized or denounced the US."),
    (7, "Basic Retrieval", "Medium",
     "Find a US-Canada Verbal Cooperation event from 2023 and report its event ID, date, and action."),
    (8, "Basic Retrieval", "Medium",
     "Find a US-China event with the United States as the source actor and China as the target, and report its action and event ID."),

    (9, "Basic Retrieval", "Difficult",
     "Find two different US-China events recorded on the same date that have different interaction types; report both event IDs and types."),
    (10, "Basic Retrieval", "Difficult",
     "Find one positive-Goldstein and one negative-Goldstein US-Canada event from 2024, and identify the date and action of each."),
    (11, "Basic Retrieval", "Difficult",
     "Find an event in the US-China dyad involving a named subnational actor, and identify its source, target, event ID, and country association."),
    (12, "Basic Retrieval", "Difficult",
     "Find all distinct US-China events in 2023 coded as reducing or breaking diplomatic relations, and list their dates and event IDs."),

    # TEMPORAL RETRIEVAL
    (13, "Temporal Retrieval", "Easy",
     "What is the most recent event between the US and Canada before 2023-06-15?"),
    (14, "Temporal Retrieval", "Easy",
     "Which US-China events were recorded on 2024-04-01?"),
    (15, "Temporal Retrieval", "Easy",
     "What US-Canada events occurred between 2022-01-01 and 2022-01-07, inclusive?"),
    (16, "Temporal Retrieval", "Easy",
     "What is the earliest recorded US-China event in 2023? Give its date, event ID, and action."),

    (17, "Temporal Retrieval", "Medium",
     "What was the average Goldstein Scale for the US-China relationship during December 2024?"),
    (18, "Temporal Retrieval", "Medium",
     "What was the latest US-China Material Conflict event on or before 2023-09-30?"),
    (19, "Temporal Retrieval", "Medium",
     "List the dates and event IDs of US-Canada Verbal Cooperation events from 2023-07-01 through 2023-09-30."),
    (20, "Temporal Retrieval", "Medium",
     "What was the first US-China event strictly after 2023-02-09? Provide its date, event ID, and action."),

    (21, "Temporal Retrieval", "Difficult",
     "What were the five most recent distinct US-China events in Q1 2023, ordered from latest to earliest?"),
    (22, "Temporal Retrieval", "Difficult",
     "Identify the most recent US-Canada Material Conflict event before 2024-01-01 and the earliest Material Cooperation event after that date; how many days separate them?"),
    (23, "Temporal Retrieval", "Difficult",
     "Which dates in 2023 had events for both the US-China and US-Canada dyads? Report the earliest three shared dates and each dyad's event count on those dates."),
    (24, "Temporal Retrieval", "Difficult",
     "For US-China in 2024, identify the first and last Verbal Conflict events and the number of days between them."),

    # TEMPORAL / TREND REASONING
    (25, "Temporal / Trend Reasoning", "Easy",
     "Did the US-China relationship improve or worsen from Q1 to Q3 2023?"),
    (26, "Temporal / Trend Reasoning", "Easy",
     "Did the US-Canada relationship improve or worsen from Q1 to Q3 2023?"),
    (27, "Temporal / Trend Reasoning", "Easy",
     "Was the mean US-China Goldstein score higher in January 2023 or December 2023?"),
    (28, "Temporal / Trend Reasoning", "Easy",
     "Was the US-Canada relationship more cooperative in 2022 or 2024 based on the annual mean Goldstein score?"),

    (29, "Temporal / Trend Reasoning", "Medium",
     "How did the US-China monthly mean Goldstein score change from January to February to March 2023?"),
    (30, "Temporal / Trend Reasoning", "Medium",
     "Did the US-Canada quarterly mean Goldstein score change sign at any point during 2024? Identify the affected quarters."),
    (31, "Temporal / Trend Reasoning", "Medium",
     "Which dyad had the greater change in annual mean Goldstein score between 2022 and 2024: US-China or US-Canada?"),
    (32, "Temporal / Trend Reasoning", "Medium",
     "Did the share of Material Conflict events in US-China relations increase or decrease from Q1 to Q3 2023?"),

    (33, "Temporal / Trend Reasoning", "Difficult",
     "Was the 2023 US-China trajectory smooth or volatile? Support the classification with the defined volatility measure."),
    (34, "Temporal / Trend Reasoning", "Difficult",
     "For US-China from 2022-2024, which consecutive pair of quarters had the largest absolute change in mean Goldstein score?"),
    (35, "Temporal / Trend Reasoning", "Difficult",
     "For each dyad, did the mean Goldstein score improve or worsen from the first half to the second half of 2023? Compare the directions."),
    (36, "Temporal / Trend Reasoning", "Difficult",
     "What was the longest sequence of consecutive months from 2022-2024 in which the US-China monthly mean Goldstein score increased each month?"),

    # VOLATILITY
    (37, "Volatility", "Easy",
     "What was the variance of event-level Goldstein scores for US-China events in January 2023?"),
    (38, "Volatility", "Easy",
     "What was the variance of event-level Goldstein scores for US-Canada events in January 2024?"),
    (39, "Volatility", "Easy",
     "Was within-month US-China Goldstein variance higher in January or February 2023?"),
    (40, "Volatility", "Easy",
     "How many months in 2023 had at least five US-Canada events and qualified for the minimum-count monthly volatility analysis?"),

    (41, "Volatility", "Medium",
     "Which dyad was more volatile overall from 2022-2024?"),
    (42, "Volatility", "Medium",
     "Was US-China more volatile in 2022 or 2023, using variance of monthly mean Goldstein scores?"),
    (43, "Volatility", "Medium",
     "Which dyad had higher within-month Goldstein variance in June 2023, considering only dyads with at least five events?"),
    (44, "Volatility", "Medium",
     "Which quarter of 2024 had the highest variance of US-Canada monthly mean Goldstein scores?"),

    (45, "Volatility", "Difficult",
     "Did the volatility ranking between US-China and US-Canada remain the same every year from 2022-2024, or did it flip?"),
    (46, "Volatility", "Difficult",
     "What was the most volatile month for the US-Canada relationship from 2022-2024, considering only months with at least five events?"),
    (47, "Volatility", "Difficult",
     "What were the three most volatile qualifying months for each dyad from 2022-2024, using within-month Goldstein variance and a five-event minimum?"),
    (48, "Volatility", "Difficult",
     "During 2023, was there a quarter when the US-China mean Goldstein score rose while event-level Goldstein variance also rose compared with the previous quarter? Identify the first such shift."),

    # AGGREGATION
    (49, "Aggregation", "Easy",
     "How many Material Conflict events occurred between the US and China in 2023?"),
    (50, "Aggregation", "Easy",
     "Which interaction type dominated the US-China relationship overall?"),
    (51, "Aggregation", "Easy",
     "How many US-Canada events were recorded in 2022?"),
    (52, "Aggregation", "Easy",
     "How many US-China events were recorded in 2024?"),

    (53, "Aggregation", "Medium",
     "What percentage of US-China events in 2023 were classified as Material Conflict?"),
    (54, "Aggregation", "Medium",
     "How many US-Canada events in Q2 2024 had positive, zero, and negative Goldstein scores?"),
    (55, "Aggregation", "Medium",
     "Which CAMEO root action was most frequent for US-China events in 2023, and how often did it occur?"),
    (56, "Aggregation", "Medium",
     "Were there more US-Canada Verbal Cooperation events in 2022 or 2024, and by how many?"),

    (57, "Aggregation", "Difficult",
     "For US-China in 2023, count events by quarter and interaction type. Which quarter-type combination had the largest count?"),
    (58, "Aggregation", "Difficult",
     "For each dyad in each year from 2022-2024, report event count, average Goldstein score, and percentage of conflict events (Verbal Conflict plus Material Conflict)."),
    (59, "Aggregation", "Difficult",
     "Among 2024 months with at least ten US-China events, which month had the highest percentage of Material Conflict events? Report the numerator and denominator."),
    (60, "Aggregation", "Difficult",
     "Across 2022-2024, which year had the largest difference between the two dyads in Material Conflict event percentage? Report both percentages and the gap."),
]


def extract_text(content):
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
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        required=True,
        choices=["event_node", "actor_edge"],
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

    args = parser.parse_args()

    load_dotenv(".env")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )

    if args.backend == "event_node":
        snapshot = "temporal_graph_memory.json"
    else:
        snapshot = "actor_edge_graph.pkl"

    agent = build_graph(
        llm,
        backend=args.backend,
        snapshot_path=snapshot,
    )

    output_dir = Path("benchmark_results")
    output_dir.mkdir(exist_ok=True)

    jsonl_path = output_dir / f"{args.backend}_results.jsonl"
    csv_path = output_dir / f"{args.backend}_results.csv"

    selected_questions = [
        q for q in QUESTIONS
        if args.start <= q[0] <= args.end
    ]

    csv_exists = csv_path.exists()

    with open(jsonl_path, "a", encoding="utf-8") as jsonl_file, \
         open(csv_path, "a", newline="", encoding="utf-8") as csv_file:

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

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        if not csv_exists:
            writer.writeheader()

        for question_id, category, difficulty, question in selected_questions:

            print(
                f"\n[{args.backend}] "
                f"Question {question_id}/60"
            )
            print(question)

            start_time = time.time()

            record = {
                "question_id": question_id,
                "category": category,
                "difficulty": difficulty,
                "backend": args.backend,
                "model": "gemini-3.5-flash-lite",
                "question": question,
                "tool_calls": [],
                "final_answer": "",
                "status": "success",
                "elapsed_seconds": None,
            }

            try:
                result = agent.invoke({
                    "messages": [
                        HumanMessage(content=question)
                    ]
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
                            final_answer = extract_text(
                                message.content
                            )

                record["tool_calls"] = tool_calls
                record["final_answer"] = final_answer

            except Exception as e:
                record["status"] = "error"
                record["final_answer"] = str(e)

            record["elapsed_seconds"] = round(
                time.time() - start_time,
                2,
            )

            jsonl_file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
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

            if question_id != selected_questions[-1][0]:
                time.sleep(args.delay)

    print("\nBenchmark run complete.")
    print("JSONL:", jsonl_path)
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()