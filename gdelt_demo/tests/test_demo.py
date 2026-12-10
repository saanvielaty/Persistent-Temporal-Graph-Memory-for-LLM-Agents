"""Run with python -m unittest discover -s gdelt_demo/tests -v after graph build."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage
from gdelt_demo.trace import Trace, load_interface, SNAPSHOTS, ROOT
from gdelt_demo.charts import graph_plot, vector_plot
from src.agent.workflow import build_graph
from src.tools.volatility import create_volatility_tool
from src.memory.graph_interface import GraphMemoryInterface

ARGS = dict(actor1="USA", actor2="CHN", start_date="2023-01-01", end_date="2023-03-31")

class TestDemo(unittest.TestCase):
    def test_graphs_and_aggregate(self):
        outputs = []
        for backend in ("actor_edge", "event_node"):
            trace = Trace(backend,load_interface(backend))
            out = trace.interface.get_events(**ARGS,limit=3)
            self.assertEqual(out["total_events"],151)
            self.assertEqual(len(out["events"]),3)
            self.assertEqual(len(trace.searches[0].matches),151)
            self.assertGreater(len(graph_plot(trace,trace.searches[0]).data),0)
            volatility = create_volatility_tool(trace.interface).invoke(
                {**ARGS,"end_date":"2023-12-31","group_by":"quarter"})
            self.assertEqual(len(trace.searches),5)
            outputs.append(volatility)
            with self.assertRaises(ValueError):
                trace.interface.get_metrics(**{**ARGS,"actor2":"GBR"})
        self.assertEqual(outputs[0],outputs[1])

    def test_langgraph_orchestration_with_stub(self):
        # Test-only deterministic LLM stub. Never used by the presentation app.
        class Stub:
            def bind_tools(self, tools):
                return self
            def invoke(self,messages):
                if messages[-1].type == "tool":
                    return AIMessage(content="Test complete.")
                return AIMessage(content="",tool_calls=[
                    {"name":"get_metrics","args":ARGS,"id":"test-call","type":"tool_call"}])
        trace=Trace("event_node",load_interface("event_node"))
        app=build_graph(Stub(),graph_interface=trace.interface)
        chunks=list(app.stream({"messages":[HumanMessage(content="Test")]},stream_mode="updates"))
        self.assertEqual([next(iter(c)) for c in chunks],["agent","tools","agent"])
        self.assertEqual(len(trace.searches),1)
        self.assertEqual(len(trace.searches[0].matches),151)

    def test_vector_instrumentation_with_stub_encoder(self):
        # Test-only vectors. The presentation app never loads this fixture.
        from src.memory.vector_memory import TemporalGDELTVectorMemory
        from src.memory.vector_adapter import VectorMemoryAdapter
        from src.memory.event_node_memory import prepare_events
        class StubEncoder:
            def encode(self,texts,**kwargs):
                rows=[]
                for text in texts:
                    vals=np.array([len(text)%17+1,len(text)%23+1,4,7],dtype=np.float32)
                    rows.append(vals/np.linalg.norm(vals))
                return np.array(rows)
        df=prepare_events(pd.read_csv(ROOT / "gdelt_embedding_ready.csv")).head(100)
        m=TemporalGDELTVectorMemory(model=StubEncoder())
        m.add_batch(df)
        t=Trace("vector",GraphMemoryInterface(VectorMemoryAdapter(m,retrieval_k=50)))
        out=t.interface.get_metrics(actor1="USA",actor2="CAN",
                                    start_date="2022-01-01",end_date="2022-12-31")
        search=t.searches[0]
        self.assertEqual(len(search.candidates),50)
        self.assertEqual(len(search.matches),out["event_count"])
        self.assertEqual(search.query_vector.shape,(4,))
        self.assertGreaterEqual(len(vector_plot(t,search).data),2)

    @unittest.skipUnless((SNAPSHOTS["vector"]/"index.faiss").exists(),"Build vector snapshot first")
    def test_real_vector(self):
        trace=Trace("vector",load_interface("vector",200))
        out=trace.interface.get_metrics(**ARGS)
        search=trace.searches[0]
        self.assertEqual(len(search.candidates),200)
        self.assertEqual(len(search.matches),out["event_count"])
        self.assertIsNotNone(search.query_vector)
        self.assertGreater(len(vector_plot(trace,search).data),1)

if __name__=="__main__":
    unittest.main()
