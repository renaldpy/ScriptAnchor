"""
Start the ScriptAnchor web UI.

Usage:
    python run_web.py

Then open http://localhost:8000 in your browser.
"""

import subprocess
import sys
from pathlib import Path

VENV_PYTHON = Path(__file__).parent / ".venv" / "Scripts" / "python.exe"
WEB_DEPS = ["fastapi", "uvicorn[standard]", "python-multipart", "jinja2"]


def _web_deps_present(python: str) -> bool:
    """True if fastapi/uvicorn/jinja2/multipart already import cleanly.

    Skips `pip install` on a clean launch: re-running it unconditionally lets
    pip's resolver silently bump shared transitive deps (e.g. opentelemetry-api,
    pulled in by fastapi) out from under the ML stack's pinned versions.
    """
    check = (
        "import fastapi, uvicorn, jinja2, multipart"
    )
    return subprocess.run([python, "-c", check]).returncode == 0


def main() -> None:
    python = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

    # Install web dependencies into the existing venv only if missing.
    if not _web_deps_present(python):
        print("Installing web dependencies…")
        subprocess.run(
            [python, "-m", "pip", "install", *WEB_DEPS, "-q"],
            check=True,
        )

    print("\nScriptAnchor is starting at http://localhost:8000\n")
    subprocess.run([
        python, "-m", "uvicorn", "web.app:app",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--reload",
    ])


if __name__ == "__main__":
    main()
