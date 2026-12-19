"""
Hugging Face Spaces Entry Point.

This file is the entry point for HF Spaces deployment.
It runs the FastAPI server with the Streamlit frontend mounted.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def run_streamlit():
    """Run Streamlit frontend in a separate thread."""
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        "src/frontend/app.py",
        "--server.port=8501",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
    ]
    subprocess.run(cmd, cwd=Path(__file__).parent.parent)


def run_fastapi():
    """Run FastAPI server."""
    import uvicorn
    uvicorn.run(
        "medical_prediction_system.api.main:app",
        host="0.0.0.0",
        port=7860,  # HF Spaces expects port 7860
        log_level="info",
    )


if __name__ == "__main__":
    # Start Streamlit in background thread
    streamlit_thread = threading.Thread(target=run_streamlit, daemon=True)
    streamlit_thread.start()

    # Give Streamlit time to start
    time.sleep(5)

    # Run FastAPI (blocking)
    run_fastapi()