"""Build missing GDELT snapshots using the project's existing builders."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = (
    ("scripts.build_actor_edge_graph", ("actor_edge_graph.pkl",)),
    ("scripts.build_event_node_graph", ("temporal_graph_memory.json",)),
    ("scripts.build_vector_memory", (
        "vector_memory/index.faiss",
        "vector_memory/metadata.pkl",
        "vector_memory/config.json",
    )),
)

def main():
    data = ROOT / "gdelt_embedding_ready.csv"
    if not data.is_file():
        raise SystemExit(f"Missing {data}. Obtain the study CSV and place it in the repository root.")
    for module, files in BUILDERS:
        if all((ROOT / name).is_file() for name in files):
            print(f"Ready: {', '.join(files)}", flush=True)
            continue
        script = ROOT / (module.replace(".", "/") + ".py")
        if not script.is_file():
            raise SystemExit(f"Missing existing builder: {script}")
        print(f"Building {module} ...", flush=True)
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)
        if not all((ROOT / name).is_file() for name in files):
            raise SystemExit(f"Builder finished without producing all expected files: {files}")
    print("All memory snapshots ready. Run: python -m gdelt_demo.launch", flush=True)

if __name__ == "__main__":
    main()
