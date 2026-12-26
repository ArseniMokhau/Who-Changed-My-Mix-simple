"""The two jobs behind a comparison of two versions.

`compare` measures two files. The answer has the report, a text of fixed sentences, and a question for the language
model. The API asks that question, because the worker itself only talks to Redis and the API.
`text` gets the answer of the language model, checks every sentence and returns the final text."""

from describe import checked_text, fixed_text, question_for
from report import load, report

FAILED = "The two files could not be compared. The log of the AI worker says why."


def compare_files(job: dict) -> dict:
    found = report(load(job["originalPath"]), load(job["suspectPath"]))
    return {"status": "completed", "report": found, "text": fixed_text(found), "question": question_for(found)}


def run_comparison_job(job: dict) -> tuple[str, dict]:
    """Which part of the comparison this is, `result` or `text`, and the answer for the API."""
    if job["kind"] == "text":
        return "text", {"text": checked_text(job["report"], job["answer"])}
    try:
        return "result", compare_files(job)
    except Exception as error:  # noqa: BLE001 - whatever happens, the API must hear about it
        print(f"The comparison failed: {error}")  # may name internal paths, so only the log gets it
        return "result", {"status": "failed", "error": FAILED}
