from langchain_core.tools import tool

from src.memory.graph_interface import GraphMemoryInterface
from src.tools.aggregation import create_aggregation_tool


def create_volatility_tool(graph_interface: GraphMemoryInterface):

    @tool
    def analyze_volatility(
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        group_by: str,
    ) -> dict:
        """
        Analyze relationship volatility between two countries across time.

        Volatility is defined as the population variance of event-level
        Goldstein scores.

        group_by must be one of:
        - month
        - quarter
        - year

        Use this tool when the question asks:
        - which period was most or least volatile
        - when volatility was highest or lowest
        - how volatility changed over time
        - whether volatility increased or decreased
        """

        aggregation_tool = create_aggregation_tool(graph_interface)

        aggregated = aggregation_tool.invoke({
            "actor1": actor1,
            "actor2": actor2,
            "start_date": start_date,
            "end_date": end_date,
            "group_by": group_by,
        })

        periods = []

        for period in aggregated["periods"]:
            variance = period.get("goldstein_variance")

            if variance is not None:
                periods.append({
                    "start_date": period["start_date"],
                    "end_date": period["end_date"],
                    "event_count": period["event_count"],
                    "mean_goldstein": period["mean_goldstein"],
                    "goldstein_variance": variance,
                })

        if not periods:
            return {
                "actor1": actor1,
                "actor2": actor2,
                "group_by": group_by,
                "periods": [],
                "most_volatile": None,
                "least_volatile": None,
                "volatility_change": None,
            }

        ranked = sorted(
            periods,
            key=lambda x: x["goldstein_variance"],
            reverse=True,
        )

        first_variance = periods[0]["goldstein_variance"]
        last_variance = periods[-1]["goldstein_variance"]

        change = last_variance - first_variance

        if change > 0:
            direction = "increased"
        elif change < 0:
            direction = "decreased"
        else:
            direction = "unchanged"

        return {
            "actor1": actor1,
            "actor2": actor2,
            "start_date": start_date,
            "end_date": end_date,
            "group_by": group_by,
            "periods": periods,
            "most_volatile": ranked[0],
            "least_volatile": ranked[-1],
            "volatility_change": {
                "first_period_variance": first_variance,
                "last_period_variance": last_variance,
                "absolute_change": change,
                "direction": direction,
            },
            "ranking_most_to_least_volatile": ranked,
        }

    return analyze_volatility