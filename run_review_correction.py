import subprocess
import sys

subprocess.run(
    [
        sys.executable,
        "pipeline/review_corrections.py"
    ]
)