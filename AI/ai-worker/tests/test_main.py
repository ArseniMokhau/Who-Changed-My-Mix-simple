"""The loop that takes jobs, with a stand-in for Redis."""

import json

import pytest

import main


class FakeRedis:
    def __init__(self, queue: str | None, job: dict | None) -> None:
        self.waiting = (f"{queue}:wait", "7") if queue else None
        self.job = job
        self.deleted: list[str] = []

    def brpop(self, _queues: list[str], timeout: int) -> tuple[str, str] | None:
        return self.waiting

    def hget(self, _key: str, _field: str) -> str | None:
        return json.dumps(self.job) if self.job else None

    def delete(self, key: str) -> None:
        self.deleted.append(key)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []
    monkeypatch.setattr(main, "send", lambda *call: calls.append(call))
    monkeypatch.setattr(main, "run_detection_job", lambda job: {"checked": job["metadataId"]})
    monkeypatch.setattr(main, "run_comparison_job", lambda job: ("result", {"compared": job["comparisonId"]}))
    return calls


def test_a_verified_file_goes_to_the_detector(sent: list[tuple]) -> None:
    connection = FakeRedis(main.DETECTION_QUEUE, {"metadataId": "a"})

    main.wait_for_job(connection)

    assert sent == [("POST", "/audio/webhook/ai-result", {"checked": "a"})]
    assert connection.deleted == ["bull:audio-analysis:7"]


def test_a_comparison_is_sent_to_its_own_address(sent: list[tuple]) -> None:
    main.wait_for_job(FakeRedis(main.COMPARISON_QUEUE, {"comparisonId": "b"}))

    assert sent == [("PUT", "/api/comparisons/b/result", {"compared": "b"})]


def test_nothing_is_sent_without_a_job(sent: list[tuple]) -> None:
    main.wait_for_job(FakeRedis(None, None))
    main.wait_for_job(FakeRedis(main.COMPARISON_QUEUE, None))

    assert sent == []


def test_the_job_is_deleted_even_when_sending_fails(sent: list[tuple], monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_call: object) -> None:
        raise ConnectionError

    monkeypatch.setattr(main, "send", fail)
    connection = FakeRedis(main.DETECTION_QUEUE, {"metadataId": "a"})

    with pytest.raises(ConnectionError):
        main.wait_for_job(connection)
    assert connection.deleted
