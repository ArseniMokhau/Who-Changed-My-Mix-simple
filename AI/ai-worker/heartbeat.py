"""Tells the API that the worker is running, with a short message in Redis every few seconds.

It has a thread of its own, so a long comparison does not look like a stopped worker."""

import json
import threading
import time
from datetime import UTC, datetime

import redis

from detection_job import model_version
from settings import WEIGHTS

KEY = "wcmm:worker"  # must match KEY in API/main-api/src/worker/worker.service.ts
EVERY_SEC = 5


def beat(connection: redis.Redis) -> None:
    """Without an end date, so that the API can still say when a stopped worker was last seen."""
    seen = datetime.now(UTC).isoformat(timespec="milliseconds")
    connection.set(KEY, json.dumps({"seenAt": seen, "modelVersion": model_version() if WEIGHTS.exists() else None}))


def keep_beating(connection: redis.Redis) -> None:
    while True:
        try:
            beat(connection)
        except redis.RedisError as error:
            print(f"No sign of life sent: {error}.")
        time.sleep(EVERY_SEC)


def start_heartbeat(connection: redis.Redis) -> None:
    threading.Thread(target=keep_beating, args=(connection,), daemon=True).start()
