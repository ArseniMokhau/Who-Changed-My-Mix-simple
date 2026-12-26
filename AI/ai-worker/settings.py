"""Settings of the worker. The defaults fit a run without Docker."""

import os
from pathlib import Path

REDIS_HOST = os.environ.get("REDIS_HOST") or "localhost"
REDIS_PORT = int(os.environ.get("REDIS_PORT") or "6379")
API_URL = (os.environ.get("API_URL") or "http://localhost:3000").rstrip("/")
WEIGHTS = Path(__file__).parent / "weights" / "mixauditor-v3.pt"
