#!/usr/bin/env python
"""Start the Streamlit dashboard."""

import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "src/dashboard/app.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
    ])
