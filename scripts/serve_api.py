#!/usr/bin/env python
"""Start the FastAPI server in production mode (no auto-reload)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
        log_level="info",
    )
