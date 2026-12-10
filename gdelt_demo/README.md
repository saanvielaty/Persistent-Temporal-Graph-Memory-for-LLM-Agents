# GDELT Memory Lab — demo

This directory is an add-on to the existing GDELT repository. It shares the
original research source, scripts, and dataset, and does not duplicate them.

## Required repository layout

    repository/
      gdelt_embedding_ready.csv
      src/
        agent/workflow.py
        agent/state.py
        memory/
        tools/
      scripts/
        build_actor_edge_graph.py
        build_event_node_graph.py
        build_vector_memory.py
      gdelt_demo/
        app.py
        charts.py
        trace.py
        prepare.py
        launch.py
        requirements-demo.txt
        .env.example
        .streamlit/config.toml
        tests/test_demo.py

The existing root workflow.py must contain the optional graph_interface
parameter so the demo can inject the instrumented memory. The dataset is the
3,034-event study subset, and must be accessible to collaborators. Track
the dataset if redistribution is permitted, or document how to obtain it.

## Run after cloning (from repository root)

Use Python 3.12. Create a virtual environment if you do not already have one.

macOS/Linux:

    python3.12 -m venv .venv
    source .venv/bin/activate

Windows PowerShell:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1

Then, on either platform:

    python -m pip install -r gdelt_demo/requirements-demo.txt
    python -m gdelt_demo.prepare
    python -m gdelt_demo.launch

The preparation step builds missing snapshots using the original scripts.
It does not overwrite complete existing snapshots. Initial MiniLM model
download and vector embedding can take several minutes.

For CPU-only PyTorch on Linux or Windows, optionally install it first:

    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

Open http://localhost:8501. The app's local launcher uses the theme under
gdelt_demo/.streamlit/. To stop, press Ctrl+C.

## Live natural-language queries

Copy gdelt_demo/.env.example to gdelt_demo/.env and fill in GEMINI_API_KEY and
GEMINI_MODEL with your credentials and supported model ID. Alternatively,
reuse the existing repository-root .env; the nested file takes priority
over the root file, and existing environment variables take priority over both.

Restart the app and select Live Gemini agent.

Try: Which quarter of 2023 was the most volatile in the relationship between
the United States and China, and which was the least volatile?

For a no-key test, choose Direct tool preview, USA / CHN, January 1 to March
31, 2023, get_events, and no interaction filter. The graphs should match 151
events. The direct mode executes real tools but does not generate an LLM answer.

## Tests (from repository root)

    python -m unittest discover -s gdelt_demo/tests -p test_demo.py -v

A valid Gemini key is required for live agent execution; the automated
orchestration test uses a test-only LLM stub.

## Keep generated and private files out of Git

The nested .gitignore protects gdelt_demo/.env. Ensure the repository-root
.gitignore also contains these entries, merging them with existing entries:

    .env
    .venv/
    __pycache__/
    *.pyc
    actor_edge_graph.pkl
    temporal_graph_memory.json
    vector_memory/
    .streamlit/secrets.toml

Do not commit your credentials. The memory snapshots can be recreated by
the provided preparation command. Use only locally generated/trusted snapshots.

## Scope

The application records actual LangGraph tool calls and memory retrieval
results. The graph layouts and vector PCA are explanatory visual projections.
Timings are interactive measurements rather than formal benchmark timings.
