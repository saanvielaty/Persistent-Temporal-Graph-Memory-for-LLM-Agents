def get_events(actor1: str, actor2: str):
    """
    Temporary mock tool.

    Later, this function will connect to the temporal graph
    and return real events between actor1 and actor2.
    """
    return [
        {
            "actor1": actor1,
            "actor2": actor2,
            "date": "2023-06-01",
            "event": "Example diplomatic event",
            "goldstein_scale": 3.5,
        },
        {
            "actor1": actor1,
            "actor2": actor2,
            "date": "2023-05-20",
            "event": "Example conflict event",
            "goldstein_scale": -2.0,
        },
    ]