from datetime import datetime
from calendar import monthrange

from langchain_core.tools import tool
from src.memory.graph_interface import GraphMemoryInterface


def create_aggregation_tool(graph_interface: GraphMemoryInterface):

    @tool
    def aggregate_by_period(
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        group_by: str,
    ) -> dict:
        """
        Aggregate geopolitical relationship metrics across multiple time periods.

        group_by must be one of:
        - month
        - quarter
        - year

        Returns event count, mean Goldstein score, Goldstein variance
        (relationship volatility), mean tone, and QuadClass counts
        for each time period.
        """

        if group_by not in {"month", "quarter", "year"}:
            raise ValueError(
                "group_by must be 'month', 'quarter', or 'year'"
            )

        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")

        if start > end:
            raise ValueError("start_date must be before end_date")

        periods = []

        current = start

        while current <= end:

            if group_by == "month":
                period_start = datetime(current.year, current.month, 1)

                last_day = monthrange(
                    current.year,
                    current.month
                )[1]

                period_end = datetime(
                    current.year,
                    current.month,
                    last_day
                )

                next_month = current.month + 1
                next_year = current.year

                if next_month == 13:
                    next_month = 1
                    next_year += 1

                next_period = datetime(
                    next_year,
                    next_month,
                    1
                )

            elif group_by == "quarter":
                quarter = ((current.month - 1) // 3) + 1

                start_month = (quarter - 1) * 3 + 1
                end_month = start_month + 2

                period_start = datetime(
                    current.year,
                    start_month,
                    1
                )

                last_day = monthrange(
                    current.year,
                    end_month
                )[1]

                period_end = datetime(
                    current.year,
                    end_month,
                    last_day
                )

                if quarter == 4:
                    next_period = datetime(
                        current.year + 1,
                        1,
                        1
                    )
                else:
                    next_period = datetime(
                        current.year,
                        end_month + 1,
                        1
                    )

            else:
                period_start = datetime(
                    current.year,
                    1,
                    1
                )

                period_end = datetime(
                    current.year,
                    12,
                    31
                )

                next_period = datetime(
                    current.year + 1,
                    1,
                    1
                )

            actual_start = max(period_start, start)
            actual_end = min(period_end, end)

            metrics = graph_interface.get_metrics(
                actor1=actor1,
                actor2=actor2,
                start_date=actual_start.strftime("%Y-%m-%d"),
                end_date=actual_end.strftime("%Y-%m-%d"),
            )

            periods.append(metrics)

            current = next_period

        return {
            "actor1": actor1,
            "actor2": actor2,
            "start_date": start_date,
            "end_date": end_date,
            "group_by": group_by,
            "periods": periods,
        }

    return aggregate_by_period