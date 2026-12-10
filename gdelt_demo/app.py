"""Run from the repository root: python -m gdelt_demo.launch"""
import os
import sys
import json
from pathlib import Path
from time import perf_counter

# Streamlit executes this file as a script; ensure imports work from any CWD.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from gdelt_demo.trace import Trace, load_interface, SNAPSHOTS, LABELS, METHODS
from gdelt_demo.charts import vector_plot, graph_plot, display_frame
from src.agent.workflow import build_graph
from src.tools.metrics import create_metrics_tool
from src.tools.event_retrieval import create_event_retrieval_tool
from src.tools.volatility import create_volatility_tool

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="GDELT | Memory Lab", page_icon="🌐", layout="wide")
st.markdown("""
<style>
.stApp {background: #0b1321; color: #e5edf7;}
.block-container {max-width: 1420px; padding-top: 2rem;}
div[data-testid="stMetric"] {background:#132235;border:1px solid #263851;
 border-radius:12px;padding:14px;}
.stCaption {color:#a2b2c6;}
.arch {display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0 20px;}
.arch-step {background:#132235;border:1px solid #344861;color:#b7c5d6;
 padding:12px 15px;border-radius:9px;flex:1;min-width:105px;text-align:center;}
.arch-active {border:2px solid #53d8ab;background:#153a35;color:#a9f5dd;font-weight:700;}
.arch-arrow {color:#73869c;}
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    "Which quarter of 2023 was the most volatile in the relationship between the United States and China, and which was the least volatile?",
    "List up to 10 material conflict events between the United States and Canada in January 2022.",
    "Compare USA–China relationship metrics in 2022 and 2023.",
    "What was the mean Goldstein score and event count between USA and Canada in 2024?",
]
st.caption("RESEARCH DEMO   /   TEMPORAL REASONING   /   GDELT")
st.title("Memory Lab")
st.write("Observe one LangGraph agent querying three alternative memory structures.")
st.caption("Dataset: USA–CHN and USA–CAN · 2022–2024 · coded event observations")

with st.sidebar:
    st.header("Experiment settings")
    backend_choices = list(LABELS)
    selected = st.multiselect("Memory backends", backend_choices,
                              default=["actor_edge"], format_func=LABELS.__getitem__)
    st.caption("Choose one backend or select all three for independent runs.")
    k_option = st.selectbox("Vector candidate limit", ["200","50","500","all"])
    k = None if k_option == "all" else int(k_option)
    mode = st.radio("Execution mode", ["Live Gemini agent","Direct tool preview"])
    st.caption("Direct tool preview runs existing Python tools without an LLM; useful if the API is unavailable.")
    model = st.text_input("Gemini model ID", value=os.getenv("GEMINI_MODEL","gemini-3.5-flash-lite"))
    st.caption("Set GEMINI_API_KEY in gdelt_demo/.env or your repository .env file. Never include the key in source code.")
    st.divider()
    for b,p in SNAPSHOTS.items():
        ready = p.is_file() if b != "vector" else all((p/f).is_file() for f in ("index.faiss","metadata.pkl","config.json"))
        st.write(("✅ " if ready else "⚠️ ") + LABELS[b])
    st.caption("Missing snapshot? Run the corresponding build command in the setup guide.")

def architecture(slot, stage, backend, direct=False):
    from html import escape
    steps = ["Question", "Gemini / agent", "Tools", LABELS[backend], "Answer"]
    if direct:
        steps = ["Parameters", "Direct tool", LABELS[backend], "Result"]
    active = {"start":0,"agent":1,"tools":2,"memory":3,"answer":4}.get(stage,0)
    if direct:
        active = {"start":0,"tools":1,"memory":2,"answer":3}.get(stage,0)
    active_steps = {active, active+1} if stage == "tools" else {active}
    def step(i):
        return f'<div class="arch-step {"arch-active" if i in active_steps else ""}">{escape(steps[i])}</div>'
    arrow = '<span class="arch-arrow">→</span>'
    both = '<span class="arch-arrow">⇄</span>'
    if direct:
        html = '<div class="arch">' + arrow.join(step(i) for i in range(4)) + '</div>'
    else:
        html = '<div class="arch">' + step(0) + arrow + step(1) + both + step(2) + both + step(3) + '</div>'
        html += '<div class="arch"><div class="arch-step">Agent (no more tool calls)</div>' + arrow + step(4) + '</div>'
        html += '<small>Highlighted phase follows actual LangGraph node updates; tools may run repeatedly.</small>'
    slot.markdown(html, unsafe_allow_html=True)

def content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p if isinstance(p,str) else str(p.get("text",""))
                         for p in content if isinstance(p,(str,dict)))
    return str(content)

def safe_output(msg):
    text = content_text(msg.content)
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text

def live_run(question, backend, trace, stage, log):
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model=model, google_api_key=os.environ["GEMINI_API_KEY"],
                                 temperature=0)
    agent = build_graph(llm, backend=backend, graph_interface=trace.interface)
    events = []
    final = ""
    usage = {}
    t = perf_counter()
    architecture(stage,"agent",backend)
    for chunk in agent.stream({"messages":[HumanMessage(content=question)]},
                              config={"recursion_limit": 30}, stream_mode="updates"):
        for node,update in chunk.items():
            if not isinstance(update,dict):
                continue
            for msg in update.get("messages",[]):
                if msg.type == "ai":
                    for key,val in (getattr(msg,"usage_metadata",None) or {}).items():
                        if isinstance(val,int):
                            usage[key] = usage.get(key,0) + val
                    calls = getattr(msg,"tool_calls",[]) or []
                    if calls:
                        for call in calls:
                            events.append({"type":"call", "tool":call["name"],
                                           "args":call["args"], "id":call.get("id")})
                        architecture(stage,"tools",backend)
                        # Real tool requests emitted; retrieval is pending.
                    else:
                        final = content_text(msg.content)
                        events.append({"type":"answer","text":final})
                elif msg.type == "tool":
                    events.append({"type":"result","tool":msg.name,"output":safe_output(msg),
                                   "id":getattr(msg,"tool_call_id",None)})
            if node == "tools":
                architecture(stage,"agent",backend)
            lines = []
            for event in events:
                name = event.get("tool","Gemini")
                if event["type"] == "call":
                    lines.append(f"- **CALL** · {name} · `{json.dumps(event['args'], ensure_ascii=False)}`")
                elif event["type"] == "result":
                    lines.append(f"- **RETURN** · {name}")
                else:
                    lines.append("- **ANSWER** · Gemini")
            lines.append(f"Observed memory searches: {len(trace.searches)}")
            log.markdown("\n".join(lines))
    architecture(stage,"answer",backend)
    return dict(answer=final,events=events,seconds=perf_counter()-t,usage=usage)

def direct_run(params, backend, trace, stage, log):
    method,args = params
    factories={"get_metrics":create_metrics_tool,"get_events":create_event_retrieval_tool,
               "analyze_volatility":create_volatility_tool}
    architecture(stage,"tools",backend,True)
    log.info(f"Executing {method} directly (no LLM)")
    t=perf_counter()
    output=factories[method](trace.interface).invoke(args)
    seconds=perf_counter()-t
    architecture(stage,"answer",backend,True)
    return dict(answer=None,events=[{"type":"call","tool":method,"args":args},
                                    {"type":"result","tool":method,"output":output}],
                seconds=seconds,usage={})

if mode == "Live Gemini agent":
    example = st.selectbox("Example questions", ["Custom question"] + EXAMPLES)
    if "question" not in st.session_state:
        st.session_state.question = EXAMPLES[0]
    if st.session_state.get("last_example") != example:
        if example != "Custom question":
            st.session_state.question = example
        st.session_state.last_example = example
    question = st.text_area("Ask the agent", key="question", height=112)
    params = None
else:
    st.info("Direct tool preview: specify retrieval parameters. This mode does not generate an LLM answer.")
    tool = st.selectbox("Tool", ["get_events","get_metrics","analyze_volatility"])
    a,b,c,d = st.columns(4)
    actor2=a.selectbox("Dyad: USA and",["CHN","CAN"])
    start=b.date_input("Start", value=pd.Timestamp("2023-01-01").date())
    end=c.date_input("End", value=pd.Timestamp("2023-03-31").date())
    args=dict(actor1="USA",actor2=actor2,start_date=start.isoformat(),end_date=end.isoformat())
    if tool=="get_events":
        args["limit"]=d.number_input("Returned events",1,100,10)
        args["quad_class"]=st.selectbox("Interaction class",[None,"1","2","3","4"])
    elif tool=="analyze_volatility":
        args["group_by"]=d.selectbox("Group by",["quarter","month","year"])
    params=(tool,args)
    question=""
run=st.button("Run experiment", type="primary")
if run:
    if not selected:
        st.error("Select at least one backend.")
    elif mode=="Live Gemini agent" and (not question.strip() or not os.getenv("GEMINI_API_KEY")):
        st.error("Enter a question and configure GEMINI_API_KEY in gdelt_demo/.env, or use Direct tool preview.")
    else:
        results={}
        st.session_state["results"]=results
        progress=st.progress(0)
        for i,backend in enumerate(selected):
            st.subheader(LABELS[backend])
            stage=st.empty()
            log=st.empty()
            architecture(stage,"start",backend,params is not None)
            try:
                log.info("Loading memory snapshot…")
                trace=Trace(backend,load_interface(backend,k))
                result=(direct_run(params,backend,trace,stage,log) if params is not None
                        else live_run(question,backend,trace,stage,log))
                result["trace"]=trace
                results[backend]=result
                st.success(f"Complete · {len(trace.searches)} memory searches · {result['seconds']:.2f}s")
            except Exception as exc:
                # Keep other backend runs available even if one fails.
                message = f"{type(exc).__name__}: {exc}"
                key = os.getenv("GEMINI_API_KEY")
                if key:
                    message = message.replace(key, "[redacted]")
                results[backend]={"error":message}
                log.error(message)
            progress.progress((i+1)/len(selected))
        st.session_state["results"]=results
        st.session_state["run_question"]=question or f"Direct: {params[0]} · {params[1]}"
        st.session_state["run_k"]=k
        st.session_state["run_model"]=model if params is None else "No LLM"

results=st.session_state.get("results",{})
if results:
    st.divider()
    st.header("Experiment results")
    st.caption(st.session_state["run_question"] + " · " + st.session_state["run_model"])
    comparison=[]
    for b,r in results.items():
        if "error" in r:
            comparison.append({"Memory":LABELS[b],"Status":"Failed"})
        else:
            searches=r["trace"].searches
            comparison.append({"Memory":LABELS[b],"Status":"Complete",
                              "Run seconds":round(r["seconds"],3),
                              "Tool calls":sum(e["type"]=="call" for e in r["events"]),
                              "Memory searches":len(searches),
                              "Retrieval seconds (sum)":round(sum(s.seconds for s in searches),3),
                              "Matched records (sum)":sum(len(s.matches) for s in searches),
                              "Tokens":r["usage"].get("total_tokens")})
    st.dataframe(pd.DataFrame(comparison),hide_index=True,width="stretch")
    st.caption("Counts across searches may include repeated events. Timings are demo measurements, not controlled benchmarks; exclude snapshot load and chart rendering.")
    tabs=st.tabs([LABELS[b] for b in results])
    for tab,(backend,r) in zip(tabs,results.items()):
        with tab:
            if "error" in r:
                st.error(r["error"])
                continue
            trace=r["trace"]
            st.subheader("Memory inventory")
            inv=trace.inventory()
            cols=st.columns(len(inv))
            for col,(name,n) in zip(cols,inv.items()):
                col.metric(name,f"{n:,}")
            st.subheader("Agent answer" if r["answer"] is not None else "Direct tool result")
            if r["answer"] is not None:
                st.markdown(r["answer"] or "The agent returned no final text.")
            else:
                st.json(r["events"][-1]["output"],expanded=False)
            st.subheader("Observed execution")
            for j,e in enumerate(r["events"],1):
                with st.expander(f"{j:02d} · {e['type'].upper()} · {e.get('tool','Gemini')}",
                                 expanded=e["type"]=="call"):
                    if e["type"]=="call":
                        st.json(e["args"])
                    elif e["type"]=="result":
                        if isinstance(e["output"],(dict,list)):
                            st.json(e["output"],expanded=False)
                        else:
                            st.write(e["output"])
                    else:
                        st.write(e["text"])
            st.subheader("Memory retrieval explorer")
            st.caption(METHODS[backend])
            if not trace.searches:
                st.info("No successful low-level memory search was observed.")
                continue
            i=st.selectbox("Observed search",range(len(trace.searches)),
                           format_func=lambda i: f"Search {i+1} · {trace.searches[i].args.get('start_date','')} → {trace.searches[i].args.get('end_date','')} · {len(trace.searches[i].matches)} matches",
                           key=f"search_{backend}")
            search=trace.searches[i]
            cols=st.columns(3 if backend=="vector" else 2)
            cols[0].metric("Matched events",len(search.matches))
            cols[1].metric("Retrieval time",f"{search.seconds*1000:.1f} ms")
            if backend=="vector":
                cols[2].metric("FAISS candidates",len(search.candidates) if search.candidates is not None else 0)
                st.code(search.query_text or "",language=None)
                st.plotly_chart(vector_plot(trace,search),width="stretch",key=f"plot_{backend}")
                st.caption("PCA visualization of true embeddings. The actual nearest-neighbor search uses all embedding dimensions; proximity in this 2D projection is illustrative.")
                if search.candidates is not None:
                    with st.expander("Ranked FAISS candidates"):
                        st.dataframe(display_frame(search.candidates),hide_index=True)
            elif not search.matches.empty:
                st.plotly_chart(graph_plot(trace,search),width="stretch",key=f"plot_{backend}")
                st.caption(f"Showing the first {min(12,len(search.matches))} actual matching events; arrows preserve stored direction. Hover to see IDs and edge details. Affiliation edges are omitted from this focused view.")
            else:
                st.info("No matching events to visualize.")
            with st.expander("Actual search arguments"):
                st.json(search.args)
            st.dataframe(display_frame(search.matches),hide_index=True,width="stretch")
            st.download_button("Export matched records CSV",search.matches.to_csv(index=False),
                               file_name=f"{backend}_search_{i+1}.csv",key=f"csv_{backend}")
            # Quantitative period outputs are from the actual tool results.
            for j,e in enumerate(r["events"]):
                out=e.get("output")
                if isinstance(out,dict) and isinstance(out.get("periods"),list) and out["periods"]:
                    df=pd.DataFrame(out["periods"])
                    if "start_date" in df and "goldstein_variance" in df:
                        st.markdown(f"**{e['tool']} · Goldstein variance by period**")
                        st.bar_chart(df.set_index("start_date")["goldstein_variance"])
