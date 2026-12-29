"""Start of the worker: takes jobs from Redis, one at a time, and sends the answers to the API.

The API puts jobs into two queues with the library Bull. Bull keeps the number of a waiting job in a list, and the
job itself under a key of its own."""

import json
import time

import redis
import requests

from comparison_job import run_comparison_job
from detection_job import run_detection_job
from heartbeat import start_heartbeat
from settings import API_URL, REDIS_HOST, REDIS_PORT

DETECTION_QUEUE = "bull:audio-analysis"
COMPARISON_QUEUE = "bull:comparison"
SEND_TIMEOUT_SEC = 30


def send(method: str, path: str, answer: dict) -> None:
    response = requests.request(method, f"{API_URL}{path}", json=answer, timeout=SEND_TIMEOUT_SEC)
    print(f"Sent the answer to {path}. Status: {response.status_code}.")


def do_job(queue: str, job: dict) -> None:
    if queue == DETECTION_QUEUE:
        send("POST", "/audio/webhook/ai-result", run_detection_job(job))
    else:
        part, answer = run_comparison_job(job)
        send("PUT", f"/api/comparisons/{job['comparisonId']}/{part}", answer)


def wait_for_job(connection: redis.Redis) -> None:
    """Waits a moment for a job and does it. A song needs much memory, so there is never more than one at a time."""
    waiting = connection.brpop([f"{DETECTION_QUEUE}:wait", f"{COMPARISON_QUEUE}:wait"], timeout=2)
    if waiting is None:
        return
    queue = waiting[0].removesuffix(":wait")
    job_key = f"{queue}:{waiting[1]}"
    print(f"Starting {job_key}.")
    data = connection.hget(job_key, "data")
    if data is None:
        print(f"{job_key} has no data.")
        return
    try:
        do_job(queue, json.loads(data))
    finally:
        connection.delete(job_key)


def main() -> None:
    connection = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    start_heartbeat(connection)
    print("Waiting for jobs.")
    while True:
        try:
            wait_for_job(connection)
        except Exception as error:  # noqa: BLE001 - one bad job must not stop the worker
            print(f"The job failed: {error}")
            time.sleep(1)


if __name__ == "__main__":
    main()
