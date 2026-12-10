"""Visualize actual returned records and actual indexed embeddings."""
from html import escape
from math import hypot
import numpy as np
import pandas as pd
import plotly.graph_objects as go

COLORS = {"actor": "#39a3ff", "event": "#f7b955", "edge": "#80b6d8"}


def base(fig, height=430):
    fig.update_layout(height=height, margin=dict(l=12, r=12, t=35, b=12),
                      template="plotly_dark", paper_bgcolor="#101c2d",
                      plot_bgcolor="#101c2d", font_color="#e5edf7")
    return fig


def vector_plot(trace, search):
    m = trace.memory
    X = m.index.reconstruct_n(0, m.index.ntotal).astype("float64")
    center = X.mean(axis=0)
    centered = X - center
    # PCA of the ACTUAL vectors, fitted on the entire stored memory.
    _, eigvecs = np.linalg.eigh(centered.T @ centered)
    basis = eigvecs[:, -2:][:, ::-1]
    xy = centered @ basis
    metadata = m.metadata.reset_index(drop=True)
    fig = go.Figure()
    fig.add_scattergl(x=xy[:,0], y=xy[:,1], mode="markers", name="Stored events",
                      marker=dict(size=5, color="#74849a", opacity=.34),
                      text=metadata["event_id"].astype(str),
                      hovertemplate="Event %{text}<extra></extra>")
    matches = set(search.matches.get("event_id", []))
    hits = search.candidates
    if hits is not None and not hits.empty:
        for name, subset, color, size in [
            ("Top-k · filtered out", hits[~hits.event_id.isin(matches)], "#eaa64f", 7),
            ("Top-k · retained", hits[hits.event_id.isin(matches)], "#53d8ab", 9),
        ]:
            if subset.empty:
                continue
            # retrieve() uses metadata.iloc; its index is the real FAISS position.
            idx = subset.index.to_numpy(dtype=int)
            custom = np.column_stack([subset.event_id.astype(str),
                                      subset.faiss_similarity_score.round(4)])
            fig.add_scattergl(x=xy[idx,0], y=xy[idx,1], mode="markers", name=name,
                              marker=dict(color=color, size=size), customdata=custom,
                              hovertemplate="Event %{customdata[0]}<br>Score %{customdata[1]}<extra></extra>")
    if search.query_vector is not None:
        point = (search.query_vector - center) @ basis
        fig.add_scatter(x=[point[0]], y=[point[1]], mode="markers", name="Query embedding",
                        marker=dict(symbol="star", size=18, color="#fef3a6",
                                    line=dict(color="#202020", width=1)))
    fig.update_xaxes(title="PC1")
    fig.update_yaxes(title="PC2")
    return base(fig)


def graph_plot(trace, search, max_events=12):
    import networkx as nx
    frame = search.matches.head(max_events)
    fig = go.Figure()
    if frame.empty:
        return base(fig)
    sub = nx.MultiDiGraph()
    backend = trace.backend
    source_graph = trace.memory.graph
    for _, row in frame.iterrows():
        a, b = str(row["actor1_id"]), str(row["actor2_id"])
        eid = int(row["global_event_id"])
        desc = str(row.get("event_description", ""))
        for n in (a,b):
            sub.add_node(n, kind="actor", name=str(source_graph.nodes[n].get("name", n)))
        if backend == "actor_edge":
            # Every retained row corresponds to the actual stored directed edge.
            sub.add_edge(a,b, key=eid, label=desc, event=eid)
        else:
            e = trace.memory.event_id_to_node[eid]
            sub.add_node(e, kind="event", name=f"E{eid}")
            sub.add_edge(a,e,label="SOURCE_OF",event=eid)
            sub.add_edge(e,b,label="TARGETS",event=eid)
    pos = nx.spring_layout(nx.Graph(sub), seed=13, k=1.5 / max(len(sub), 1)**0.5)
    # Curved arrows distinguish parallel events and opposite direction.
    groups = {}
    for a,b,key,data in sub.edges(keys=True,data=True):
        pair = tuple(sorted((a,b)))
        groups.setdefault(pair, []).append((a,b,key,data))
    for edges in groups.values():
        for i,(a,b,key,d) in enumerate(edges):
            A,B = np.array(pos[a]),np.array(pos[b])
            delta=B-A
            mag=hypot(*delta)
            if mag < 1e-8:
                continue
            normal=np.array([-delta[1],delta[0]])/mag
            offset=(i-(len(edges)-1)/2)*.16
            if a>b:
                offset=-offset
            control=(A+B)/2+normal*offset
            t=np.linspace(.06,.91,35)[:,None]
            points=(1-t)**2*A+2*(1-t)*t*control+t*t*B
            label=f"{escape(d['label'])}<br>Event {d['event']}<br>{escape(a)} → {escape(b)}"
            fig.add_scatter(x=points[:,0],y=points[:,1],mode="lines",
                            line=dict(color=COLORS["edge"],width=1.5),
                            text=[label]*len(points),hoverinfo="text",showlegend=False)
            fig.add_annotation(x=points[-1,0],y=points[-1,1],
                               ax=points[-4,0],ay=points[-4,1],xref="x",yref="y",
                               axref="x",ayref="y",text="",showarrow=True,
                               arrowhead=3,arrowsize=1.3,arrowcolor=COLORS["edge"])
    for kind in ("actor","event"):
        nodes=[n for n,d in sub.nodes(data=True) if d["kind"]==kind]
        if not nodes:
            continue
        names=[sub.nodes[n]["name"] for n in nodes]
        fig.add_scatter(x=[pos[n][0] for n in nodes],y=[pos[n][1] for n in nodes],
                        mode="markers+text" if kind=="actor" else "markers",
                        text=names if kind=="actor" else nodes, textposition="top center",
                        hovertext=[f"{escape(n)} · {escape(sub.nodes[n]['name'])}" for n in nodes],
                        hoverinfo="text", name=kind.capitalize(),
                        marker=dict(size=27 if kind=="actor" else 13,
                                    color=COLORS[kind],symbol="circle" if kind=="actor" else "square"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False,scaleanchor="x",scaleratio=1)
    return base(fig)


def display_frame(frame):
    """Small readable subset of actual match records; full rows remain available."""
    cols = ["global_event_id","event_id","day","actor1_id","actor2_id",
            "actor1_country","actor2_country","Actor1_country","Actor2_country",
            "event_description","EventDescription","goldstein_scale","GoldsteinScale",
            "faiss_similarity_score"]
    return frame[[c for c in cols if c in frame.columns]]
