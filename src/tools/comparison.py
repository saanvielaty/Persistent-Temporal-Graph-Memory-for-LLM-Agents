from langchain_core.tools import tool
from src.memory.graph_interface import GraphMemoryInterface


def create_comparison_tool(graph_interface: GraphMemoryInterface):

    @tool
    def compare_periods(
        actor1: str,
        actor2: str,
        start_date_1: str,
        end_date_1: str,
        start_date_2: str,
        end_date_2: str,
    ) -> dict:
        """
        Compare geopolitical relationship metrics between two time periods
        for the same pair of countries.

        Returns metrics for both periods and changes in mean Goldstein score,
        Goldstein variance, mean tone, and event count.
        """

        period1 = graph_interface.get_metrics(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date_1,
            end_date=end_date_1,
        )

        period2 = graph_interface.get_metrics(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date_2,
            end_date=end_date_2,
        )

        def diff(key):
            a = period1.get(key)
            b = period2.get(key)

            if a is None or b is None:
                return None

            return b - a

        return {
            "actor1": actor1,
            "actor2": actor2,
            "period1": period1,
            "period2": period2,
            "change": {
                "event_count": diff("event_count"),
                "mean_goldstein": diff("mean_goldstein"),
                "goldstein_variance": diff("goldstein_variance"),
                "mean_avg_tone": diff("mean_avg_tone"),
            },
        }

    return compare_periods