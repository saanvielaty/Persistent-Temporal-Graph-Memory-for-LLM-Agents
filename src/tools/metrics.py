from langchain_core.tools import tool
from src.memory.graph_interface import GraphMemoryInterface


def create_metrics_tool(graph_interface: GraphMemoryInterface):

    @tool
    def get_metrics(
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
    ) -> dict:
        """
        Retrieve aggregate geopolitical relationship metrics between two
        countries within a date range.

        Returns event count, mean Goldstein score, Goldstein variance
        used as relationship volatility, mean tone, and QuadClass counts.

        Use ISO country codes such as USA, CHN, or CAN.
        Dates must use YYYY-MM-DD format.
        """
        return graph_interface.get_metrics(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
        )

    return get_metrics