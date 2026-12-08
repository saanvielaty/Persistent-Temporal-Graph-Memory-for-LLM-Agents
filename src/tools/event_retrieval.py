from typing import Optional

from langchain_core.tools import tool

from src.memory.graph_interface import GraphMemoryInterface


def create_event_retrieval_tool(
    graph_interface: GraphMemoryInterface,
):

    @tool
    def get_events(
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        quad_class: Optional[str] = None,
        bidirectional: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> dict:
        """
        Retrieve geopolitical events between two countries within a date range.

        Use ISO country codes such as USA, CHN, or CAN.
        Dates must use YYYY-MM-DD format.

        quad_class is optional and may be used to filter interaction type.
        Use:
        1 = Verbal Cooperation
        2 = Material Cooperation
        3 = Verbal Conflict
        4 = Material Conflict

        bidirectional=True retrieves events in both directions between the dyad.

        limit controls how many matching events are returned.
        offset can be used to retrieve additional pages of results.
        """

        return graph_interface.get_events(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
            quad_class=quad_class,
            bidirectional=bidirectional,
            limit=limit,
            offset=offset,
        )

    return get_events