"""Launch Streamlit with the demo-specific theme and repository imports."""
from pathlib import Path
import subprocess
import sys


def main():
    demo_dir = Path(__file__).resolve().parent
    # Streamlit reads .streamlit/config.toml from its working directory.
    command = [sys.executable, "-m", "streamlit", "run", str(demo_dir / "app.py")]
    try:
        return subprocess.call(command, cwd=demo_dir)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
