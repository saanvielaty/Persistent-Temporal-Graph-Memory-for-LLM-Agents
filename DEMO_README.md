# GDELT Memory Lab

A Streamlit demonstration of the existing LangGraph agent and three memory backends.

## Repository prerequisites

This add-on belongs at the root of the existing GDELT research repository. It uses the original `src/` modules and the three snapshot-builders in `scripts/`. The study dataset must be available at `gdelt_embedding_ready.csv` in the root (the 3,034-event USA–China and USA–Canada dataset for 2022–2024). Ensure collaborators can obtain this exact dataset; track it in Git only if the project permits redistribution.

When installing the add-on, merge `.env.example` and `.streamlit/config.toml` if you already have them. The supplied `src/agent/workflow.py` is based on the original uploaded workflow, with optional instrumented-interface injection; review its diff before replacing a more recent version. Preserve the original README and requirements.

Add these entries to the existing root `.gitignore`:

    .env
    .venv/
    __pycache__/
    *.pyc
    actor_edge_graph.pkl
    temporal_graph_memory.json
    vector_memory/
    .streamlit/secrets.toml

Never commit keys, environments, caches or generated snapshots.

## Quick start after cloning

Python 3.12 recommended.

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
```

From the repository root, build missing snapshots and launch:

```bash
python -m demo.prepare
python -m streamlit run demo/app.py
```

The first vector build downloads the MiniLM model and may take several minutes. For CPU-only PyTorch on Windows/Linux, install it before the requirements with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Open http://localhost:8501. The Direct tool preview requires no Gemini key. Use USA / CHN, 2023-01-01 through 2023-03-31, get_events, no interaction filter; both graph backends should find 151 matching events.

For live natural-language queries, copy `.env.example` to `.env` and fill in your own Gemini API key and enabled model ID. Restart Streamlit. Choose Live Gemini agent, select memory backend(s), and submit a question.

Example prompt:

> Which quarter of 2023 was the most volatile in the relationship between the United States and China, and which was the least volatile?

## Tests

```bash
python -m unittest discover -s tests -p test_demo.py -v
```

Tests use the supplied study dataset and generated snapshots. They include a deterministic test-only LLM stub; the live application calls Gemini. The real vector test requires the MiniLM model downloaded or cached. Live Gemini calls require valid credentials and were not tested with a live key.

## Notes

The UI shows actual tool calls, tool results and retrieval records. Embedding PCA and graph layouts are explanatory projections, not algorithmic execution paths. Compare mode reruns the agent independently for each backend; displayed timings include interactive overhead and are not formal benchmarks. Use the original benchmark scripts for research measurements.
