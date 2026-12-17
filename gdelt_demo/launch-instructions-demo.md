# GDELT Memory Lab — Demo

An interactive Streamlit application demonstrating a LangGraph-based
LLM agent using three different memory architectures:

- **Vector memory:** FAISS-based semantic retrieval.
- **Actor-edge graph memory:** Actors represented as nodes and events as edges.
- **Event-node graph memory:** Actors and events represented as separate nodes.

The application allows users to ask natural-language questions, observe
agent execution, visualize retrieved information, and compare the three
memory architectures.

## 1. Prerequisites

Before running the demo, make sure you have:

- Python 3.12 (recommended)
- Git
- Visual Studio Code (optional but recommended)
- An internet connection for initial setup
- A Gemini API key (required only for live LLM queries)

## 2. Repository structure

The demo uses the existing research project's source code, dataset,
and memory-building scripts.

Your repository should have the following structure:

```text
repository/
├── gdelt_embedding_ready.csv
├── requirements.txt
├── README.md
├── src/
│   ├── agent/
│   │   ├── workflow.py
│   │   └── state.py
│   ├── memory/
│   └── tools/
├── scripts/
│   ├── build_actor_edge_graph.py
│   ├── build_event_node_graph.py
│   └── build_vector_memory.py
└── gdelt_demo/
    ├── __init__.py
    ├── app.py
    ├── charts.py
    ├── trace.py
    ├── prepare.py
    ├── launch.py
    ├── requirements-demo.txt
    ├── .env.example
    ├── .gitignore
    ├── .streamlit/
    │   └── config.toml
    ├── tests/
    │   └── test_demo.py
    └── README.md
```

The existing `src/agent/workflow.py` must support the optional
`graph_interface` parameter, which allows the demo to observe memory
retrieval operations.

The dataset contains 3,034 GDELT events covering USA–China and
USA–Canada interactions between 2022 and 2024.

## 3. Download and open the repository

### Download using Git

Open your terminal and run:

```bash
git clone <repository-url>
cd <repository-name>
```

Replace the placeholders with the actual GitHub repository URL
and repository name.

Alternatively, download the repository from GitHub by selecting
**Code > Download ZIP**, and extract the ZIP file.

### Option A: Using Visual Studio Code

1. Open Visual Studio Code.
2. Select **File > Open Folder**.
3. Open the downloaded or cloned repository folder.
4. Select **Terminal > New Terminal**.

### Option B: Using your system terminal

- **Windows:** Open PowerShell.
- **macOS:** Open the Terminal application.
- **Linux:** Open your preferred terminal.

Navigate to the repository using `cd`:

```bash
cd path/to/repository
```

**Important:** Run all the following commands from the repository root,
not from inside the `gdelt_demo/` directory.

To verify that you are in the correct directory, run:

```bash
ls
```

You should see the `src/`, `scripts/`, and `gdelt_demo/` directories.

## 4. Install Python 3.12

If you already have Python 3.12 installed, skip to Step 5.

### Windows

Check whether Python 3.12 is installed:

```powershell
py -3.12 --version
```

If it is not installed:

1. Visit https://www.python.org/downloads/
2. Download the Python 3.12 Windows installer.
3. Run the installer.
4. Enable **Add Python to PATH** if the installer offers this option.
5. Restart your terminal.

Verify the installation:

```powershell
py -3.12 --version
```

### macOS / Linux

Check whether Python 3.12 is installed:

```bash
python3.12 --version
```

On macOS, install Python 3.12 using Homebrew:

```bash
brew install python@3.12
```

If Homebrew is not installed, follow the instructions at https://brew.sh/.

Alternatively, download the official Python installer from
https://www.python.org/downloads/.

On Linux, install Python 3.12 using your distribution's package manager.

Verify the installation:

```bash
python3.12 --version
```

The output should display Python 3.12.x.

## 5. Create and activate a virtual environment

A virtual environment isolates the project's Python dependencies.

If you already have a compatible Python 3.12 environment,
you can reuse it.

### Windows (PowerShell)

Create the virtual environment:

```powershell
py -3.12 -m venv .venv312
```

Activate it:

```powershell
.\.venv312\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then attempt activation again.

### macOS / Linux

Create the virtual environment:

```bash
python3.12 -m venv .venv312
```

Activate it:

```bash
source .venv312/bin/activate
```

### Verify activation

Your terminal prompt should begin with `(.venv312)`.

Run:

```bash
python --version
```

The Python version should be 3.12.x.

## 6. Install dependencies

With the virtual environment activated, run the following commands.

These commands are the same for Windows, macOS, and Linux.

```bash
python -m pip install --upgrade pip
python -m pip install -r gdelt_demo/requirements-demo.txt
```

This installs Streamlit, Plotly, LangGraph, FAISS, NetworkX,
Sentence Transformers, and the other required dependencies.

The installation may take several minutes.

### Optional: CPU-only PyTorch

On Windows or Linux, users who do not require GPU support can
optionally install CPU-only PyTorch before installing the demo
requirements:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 7. Configure the Gemini API key

A Gemini API key is required for live natural-language queries.

If you only want to test memory retrieval and visualizations,
you can skip this step and use **Direct tool preview** mode.

### Obtain an API key

1. Visit https://aistudio.google.com/api-keys.
2. Sign in with your Google account.
3. Click **Create API key**, or use an existing key.
4. Select or create a project.
5. Copy the API key.

### Windows (PowerShell)

Create a local `.env` file if one does not already exist:

```powershell
Copy-Item gdelt_demo/.env.example gdelt_demo/.env
```

### macOS / Linux

Create a local `.env` file if one does not already exist:

```bash
cp gdelt_demo/.env.example gdelt_demo/.env
```

### Add your credentials

Open the newly created `gdelt_demo/.env` file in Visual Studio Code
or another text editor.

Enter your API key:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

If this Gemini model is unavailable for your account, replace the
model ID with one that your account supports.

If you already have a configured `.env` file in the repository root,
you can reuse it instead.

**Never commit your actual API key or `.env` file to GitHub.
Each collaborator should obtain their own API key.**

## 8. Prepare the memory backends

From the repository root, run:

```bash
python -m gdelt_demo.prepare
```

This automatically builds any missing snapshots using the existing
research project's memory-building scripts.

The generated snapshots are:

| Memory backend | Snapshot |
| --- | --- |
| Actor-edge graph | `actor_edge_graph.pkl` |
| Event-node graph | `temporal_graph_memory.json` |
| Vector memory | `vector_memory/` |

Existing complete snapshots are reused.

The first vector memory build may take several minutes because
the MiniLM embedding model must be downloaded and the dataset
must be embedded.

This step is normally required only once.

### Optional: Build memories manually

The memory snapshots can also be built individually:

```bash
python -m scripts.build_actor_edge_graph
python -m scripts.build_event_node_graph
python -m scripts.build_vector_memory
```

## 9. Launch the demo

Run the following command from the repository root:

```bash
python -m gdelt_demo.launch
```

The Streamlit application should open automatically in your browser.

If it does not, open the following URL manually:

http://localhost:8501

Keep the terminal running while using the application.

To stop the application, press `Ctrl+C` in the terminal.

## 10. Using the demo

### Direct tool preview

This mode executes the original memory retrieval and analytical tools
without calling the LLM.

It does not require a Gemini API key.

1. Select **Direct tool preview**.
2. Select a memory backend.
3. Select a retrieval or analytical tool.
4. Specify the relevant actors and date range.
5. Click **Run experiment**.

The application displays actual retrieval results and interactive
memory visualizations, without generating an LLM answer.

### Live Gemini agent

This mode uses the actual LangGraph agent and Gemini API.

1. Ensure your API key is configured.
2. Select **Live Gemini agent**.
3. Select one or more memory backends.
4. Enter a natural-language question.
5. Click **Run experiment**.

The application displays:

- Agent execution stages
- Selected tools
- Tool arguments
- Tool results
- Memory retrieval visualizations
- Generated final answers
- Retrieval and execution statistics

Selecting multiple memory backends runs the agent independently
against each selected backend.

## 11. Example experiments

### Experiment 1: Basic event retrieval

To test the application without an API key, use:

| Setting | Value |
| --- | --- |
| Execution mode | Direct tool preview |
| Memory backend | Actor-edge graph |
| Tool | `get_events` |
| Countries | USA / CHN |
| Start date | 2023-01-01 |
| End date | 2023-03-31 |
| Interaction filter | None |

Click **Run experiment**.

The actor-edge graph should identify 151 matching events.

Repeat the experiment using the event-node graph. It should
also identify 151 matching events.

### Experiment 2: Vector memory

Repeat the previous experiment using vector memory with a
candidate limit of 200.

Observe the embedding visualization, retrieved candidates,
and retained events.

The vector backend may return fewer matching events because
semantic ranking is performed before metadata filtering.

### Experiment 3: Natural-language reasoning

Select **Live Gemini agent** and enter:

> What happened between the United States and Canada on January 1, 2022?

Observe the agent selecting tools, retrieving information,
and generating its final answer.

### Experiment 4: Compare all three memories

Select all three memory backends and enter:

> Which quarter of 2023 was the most volatile in the relationship between the United States and China, and which was the least volatile?

Compare how the memory architectures retrieve information
and how the retrieved information influences the final answer.

## 12. Automated testing

From the repository root, run:

```bash
python -m unittest discover -s gdelt_demo/tests -p test_demo.py -v
```

The tests verify the graph memory retrieval, vector retrieval
instrumentation, visualization generation, and LangGraph
orchestration.

The LangGraph orchestration test uses a test-only LLM stub.

Live Gemini execution requires valid credentials and should
be tested separately.

## 13. Running the demo again

After completing the initial setup, you do not need to reinstall
dependencies or rebuild the memory snapshots every time.

Simply open a terminal in the repository root and activate
your virtual environment.

### Windows (PowerShell)

```powershell
.\.venv312\Scripts\Activate.ps1
python -m gdelt_demo.launch
```

### macOS / Linux

```bash
source .venv312/bin/activate
python -m gdelt_demo.launch
```

Open http://localhost:8501 if the browser does not open automatically.

## 14. Troubleshooting

| Problem | Solution |
| --- | --- |
| Python 3.12 not found | Install Python 3.12 and restart the terminal. |
| ModuleNotFoundError | Activate the virtual environment and install the demo requirements. |
| Dataset not found | Ensure `gdelt_embedding_ready.csv` is in the repository root. |
| Memory snapshot missing | Run `python -m gdelt_demo.prepare`. |
| Gemini API key missing | Configure the `.env` file. |
| Gemini authentication error | Verify your API key. |
| Gemini model unavailable | Update `GEMINI_MODEL` to a supported model ID. |
| Gemini quota exceeded | Check your API usage or use Direct tool preview. |
| Embedding model download fails | Check your internet connection and retry preparation. |
| Browser does not open | Navigate to http://localhost:8501 manually. |
| Hidden files on macOS | Press `Command + Shift + .` in Finder. |

## 15. GitHub and security

Make sure the repository-root `.gitignore` includes:

```gitignore
.env
.venv/
.venv312/
__pycache__/
*.pyc
actor_edge_graph.pkl
temporal_graph_memory.json
vector_memory/
.streamlit/secrets.toml
```

Do not commit:

- API keys or personal `.env` files
- Virtual environments
- Generated memory snapshots
- Python cache files

Memory snapshots can be recreated using the preparation command.

Only use locally generated or trusted memory snapshots.

## 16. Implementation notes

The application uses the original research project's LangGraph
workflow and memory implementations.

The execution trace records actual tool calls, tool results,
and memory retrieval operations.

Graph layouts and vector PCA projections are explanatory visual
representations of retrieved information.

The two graph architectures differ in both event representation
and actor granularity.

The vector backend uses semantic candidate ranking followed by
metadata filtering, which may produce incomplete retrieval results
when the candidate limit is restricted.

The displayed execution times are intended for demonstration purposes.
Use the original benchmarking scripts for controlled performance
evaluation.

The dataset is restricted to USA–China and USA–Canada interactions
between 2022 and 2024. Questions outside this scope may not have
sufficient supporting evidence.
Timings are interactive measurements rather than formal benchmark timings.
