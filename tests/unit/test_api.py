"""
The endpoints with a fake speech model and diarizer. They need upstream's "app" package, so they only run inside the
built image (or an environment with tinyasr-service installed).
"""

import asyncio
import io
import json
import logging
import os
import time
import wave
from threading import BoundedSemaphore

import pytest

for name, value in {"API_KEY": "test-key", "ASR_LANGUAGES": "en,pt", "MCP_ENABLED": "false"}.items():
    os.environ.setdefault(name, value)

pytest.importorskip("app.webservice")

from app import service, webservice  # noqa: E402
from app.config import CONFIG  # noqa: E402
from app.results import build_result  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from tinyasr_diarize import api  # noqa: E402
from tinyasr_diarize.config import Config  # noqa: E402
from tinyasr_diarize.engine import DiarizationCancelled, DiarizationError, DiarizationTimeout  # noqa: E402

KEY = {"Authorization": f"Bearer {CONFIG.API_KEY}"}
TURNS = [(0.0, 1.0, 1), (1.0, 3.0, 0)]


def segment(index, words):
    words = [{"word": w, "start": s, "end": e} for w, s, e in words]
    text = "".join(w["word"] for w in words)
    return {
        "id": index,
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": text,
        "formatted": text.strip() if not index else text,
        "words": words,
    }


# One segment that two speakers share
SEGMENTS = [segment(0, [(" How", 0.1, 0.4), (" are", 0.45, 0.6), (" you?", 0.65, 0.9), (" Fine.", 1.5, 1.9)])]


class FakeDiarizer:
    def __init__(self, turns=TURNS, error=None, delay=0):
        self.turns, self.error, self.delay, self.calls = turns, error, delay, []

    def diarize(self, audio, min_speakers=None, max_speakers=None, cancel=None):
        self.calls.append((len(audio), min_speakers, max_speakers))
        time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.turns


def wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(bytes(2 * 16000 * 2))
    return buffer.getvalue()


AUDIO = wav()


def openai_request(client, headers=KEY, **data):
    files = {"file": ("talk.wav", AUDIO)}
    return client.post("/v1/audio/transcriptions", headers=headers, files=files, data={"model": "x"} | data)


def asr_request(client, headers=KEY, **params):
    return client.post("/asr", headers=headers, files={"audio_file": ("talk.wav", AUDIO)}, params=params)


# Requests that must behave as upstream does, taken before anything is installed and compared afterwards
UNCHANGED = [
    (openai_request, {}),
    (openai_request, {"response_format": "verbose_json", "timestamp_granularities[]": "word"}),
    (openai_request, {"response_format": "srt"}),
    (openai_request, {"stream": "true", "language": "en"}),
    (openai_request, {"language": "xx"}),
    (openai_request, {"headers": {}}),
    (asr_request, {}),
    (asr_request, {"output": "json", "word_timestamps": "true"}),
    (asr_request, {"output": "vtt", "language": "pt"}),
    (asr_request, {"language": "xx"}),
    (asr_request, {"headers": {}}),
]


def snapshot(client):
    responses = [send(client, **arguments) for send, arguments in UNCHANGED]
    return [(r.status_code, r.content, r.headers.get("content-type")) for r in responses]


@pytest.fixture(scope="module", autouse=True)
def fake_model():
    patch = pytest.MonkeyPatch()
    result = lambda segments, audio: build_result(segments, "en", len(audio) / 16000)  # noqa: E731
    patch.setattr(service.asr_model, "transcribe", lambda audio, *args: result(SEGMENTS, audio))
    patch.setattr(service.asr_model, "segments", lambda audio, *args: iter(SEGMENTS))
    patch.setattr(service.asr_model, "choose_language", lambda audio, candidates=None: "en")
    service.model_ready.set()
    yield patch
    patch.undo()


@pytest.fixture(scope="module")
def upstream(fake_model):
    client = TestClient(webservice.app)
    schema = client.get("/openapi.json").json()
    return snapshot(client), schema


@pytest.fixture
def install(upstream):
    def run(diarizer=None, config=None):
        diarizer = diarizer or FakeDiarizer()
        api.install(webservice.app, config or Config(), diarizer)
        return TestClient(webservice.app), diarizer

    return run


def test_requests_without_diarization_behave_as_upstream(upstream, install):
    client, diarizer = install()
    assert snapshot(client) == upstream[0]
    assert openai_request(client, min_speakers=5, max_speakers=2).content == upstream[0][0][1]
    assert asr_request(client, diarize="false", min_speakers=5, max_speakers=2).content == upstream[0][6][1]
    assert diarizer.calls == []


def properties(schema, path):
    operation = schema["paths"][path]["post"]
    content = next(iter(operation["requestBody"]["content"].values()))
    body = schema["components"]["schemas"][content["schema"]["$ref"].rsplit("/", 1)[1]]["properties"]
    parameters = {p["name"]: p for p in operation.get("parameters", [])}
    return operation, body, parameters


def test_schema_lists_each_path_once_with_the_new_parameters(upstream, install):
    before = upstream[1]
    client, _ = install()
    install()  # installing again must not add routes
    schema = client.get("/openapi.json").json()
    assert sorted(schema["paths"]) == sorted(before["paths"])
    assert len([r for r in webservice.app.router.routes if getattr(r, "path", None) == "/asr"]) == 1

    for path in ("/asr", "/v1/audio/transcriptions"):
        old, old_body, old_parameters = properties(before, path)
        new, new_body, new_parameters = properties(schema, path)
        assert list(schema["paths"][path]) == ["post"]
        assert (new["operationId"], new["tags"], new["security"]) == (old["operationId"], old["tags"], old["security"])
        added = {"min_speakers", "max_speakers"} | ({"diarize"} if path == "/asr" else set())
        assert set(new_body) | set(new_parameters) == set(old_body) | set(old_parameters) | added
    assert "diarized_json" in properties(schema, "/v1/audio/transcriptions")[1]["response_format"]["enum"]


def test_diarized_json(install, caplog):
    client, diarizer = install()
    with caplog.at_level(logging.INFO, logger="tinyasr_diarize"):
        response = openai_request(client, response_format="diarized_json", min_speakers=1, max_speakers=3)
    assert response.status_code == 200
    assert response.json() == {
        "task": "transcribe",
        "duration": 2.0,
        "text": "How are you? Fine.",
        "segments": [
            {"type": "transcript.text.segment", "id": "seg_001", "start": 0.1, "end": 0.9, "text": "How are you?",
             "speaker": "A"},
            {"type": "transcript.text.segment", "id": "seg_002", "start": 1.5, "end": 1.9, "text": "Fine.",
             "speaker": "B"},
        ],
        "usage": {"type": "duration", "seconds": 2},
    }  # fmt: skip
    assert diarizer.calls == [(32000, 1, 3)]
    assert "2.0s of audio" in caplog.text and "2 speakers" in caplog.text
    assert "How are" not in caplog.text and "Fine" not in caplog.text


def test_diarized_stream(install):
    client, _ = install()
    plain = openai_request(client, response_format="diarized_json").json()
    response = openai_request(client, response_format="diarized_json", stream="true")
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache" and response.headers["x-accel-buffering"] == "no"
    events = [json.loads(line.removeprefix("data: ")) for line in response.text.split("\n\n") if line]
    assert events[:-1] == plain["segments"]
    assert events[-1] == {"type": "transcript.text.done", "text": plain["text"], "usage": plain["usage"]}


def test_asr_json(install):
    client, diarizer = install()
    data = asr_request(client, diarize="true", output="json", word_timestamps="true").json()
    assert data["text"] == "How are you? Fine."
    assert [(s["id"], s["speaker"], s["text"]) for s in data["segments"]] == [
        (0, "SPEAKER_00", " How are you?"),
        (1, "SPEAKER_01", " Fine."),
    ]
    assert [(w["word"], w["speaker"]) for w in data["words"]] == [
        ("How", "SPEAKER_00"), ("are", "SPEAKER_00"), ("you?", "SPEAKER_00"), ("Fine.", "SPEAKER_01"),
    ]  # fmt: skip
    assert "words" not in asr_request(client, diarize="true", output="json").json()
    assert diarizer.calls[0] == (32000, None, None)


@pytest.mark.parametrize(
    "output, expected",
    [
        ("txt", "[SPEAKER_00]: How are you?\n[SPEAKER_01]: Fine.\n"),
        (
            "srt",
            "1\n00:00:00,100 --> 00:00:00,900\n[SPEAKER_00]: How are you?\n\n"
            "2\n00:00:01,500 --> 00:00:01,900\n[SPEAKER_01]: Fine.\n\n",
        ),
        (
            "vtt",
            "WEBVTT\n\n00:00.100 --> 00:00.900\n[SPEAKER_00]: How are you?\n\n"
            "00:01.500 --> 00:01.900\n[SPEAKER_01]: Fine.\n\n",
        ),
        ("tsv", "start\tend\ttext\n100\t900\t[SPEAKER_00]: How are you?\n1500\t1900\t[SPEAKER_01]: Fine.\n"),
    ],
)
def test_asr_text_formats(install, output, expected):
    client, _ = install()
    response = asr_request(client, diarize="true", output=output)
    assert response.text == expected
    assert response.headers["content-type"].startswith(webservice.MEDIA_TYPES[output])
    assert response.headers["content-disposition"] == f'attachment; filename="talk.wav.{output}"'
    assert response.headers["asr-engine"] == "tinyasr"


def test_subtitle_line_limits_still_apply(install, monkeypatch):
    monkeypatch.setattr(CONFIG, "SUBTITLE_MAX_LINE_WIDTH", 8)
    monkeypatch.setattr(CONFIG, "SUBTITLE_MAX_LINE_COUNT", 1)
    client, _ = install()
    assert asr_request(client, diarize="true", output="srt").text == (
        "1\n00:00:00,100 --> 00:00:00,600\n[SPEAKER_00]: How are\n\n"
        "2\n00:00:00,650 --> 00:00:00,900\n[SPEAKER_00]: you?\n\n"
        "3\n00:00:01,500 --> 00:00:01,900\n[SPEAKER_01]: Fine.\n\n"
    )
    monkeypatch.setattr(CONFIG, "SUBTITLE_MAX_LINE_COUNT", 2)
    monkeypatch.setattr(CONFIG, "SUBTITLE_HIGHLIGHT_WORDS", True)
    highlighted = asr_request(client, diarize="true", output="vtt").text
    assert highlighted.count("WEBVTT") == 1
    assert highlighted.count("[SPEAKER_00]: ") == 3 and "[SPEAKER_00]: <u>How</u> are\nyou?" in highlighted


@pytest.mark.parametrize("output, empty", [("txt", "\n"), ("srt", ""), ("vtt", "WEBVTT\n\n"), ("tsv", "start\tend\ttext\n")])
def test_no_speech(install, fake_model, monkeypatch, output, empty):
    monkeypatch.setattr(service.asr_model, "transcribe", lambda *args: build_result([], None, 2.0))
    client, diarizer = install()
    assert asr_request(client, diarize="true", output=output).text == empty
    assert openai_request(client, response_format="diarized_json").json()["segments"] == []
    assert diarizer.calls == []


def test_min_above_max(install):
    client, diarizer = install()
    response = openai_request(client, response_format="diarized_json", min_speakers=3, max_speakers=2)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "min_speakers"
    assert asr_request(client, diarize="true", min_speakers=3, max_speakers=2).status_code == 422
    assert diarizer.calls == []


@pytest.mark.parametrize("name", ["min_speakers", "max_speakers"])
def test_counts_below_one(install, name):
    client, _ = install()
    response = openai_request(client, response_format="diarized_json", **{name: 0})
    assert (response.status_code, response.json()["error"]["param"]) == (400, name)
    assert asr_request(client, diarize="true", **{name: 0}).status_code == 422


def test_disabled(install):
    client, diarizer = install(config=Config(enabled=False))
    response = openai_request(client, response_format="diarized_json")
    assert (response.status_code, response.json()["error"]["code"]) == (400, "diarization_disabled")
    assert asr_request(client, diarize="true").status_code == 422
    assert openai_request(client).status_code == 200
    assert asr_request(client).status_code == 200
    assert diarizer.calls == []


@pytest.mark.parametrize(
    "error, status, code",
    [
        (DiarizationError("Speaker diarization failed"), 500, "diarization_failed"),
        (DiarizationTimeout("Speaker diarization timed out"), 504, "diarization_timeout"),
    ],
)
def test_failures(install, error, status, code):
    client, _ = install(FakeDiarizer(error=error))
    for stream in ("false", "true"):
        response = openai_request(client, response_format="diarized_json", stream=stream)
        assert response.status_code == status
        assert response.json()["error"] == {"message": str(error), "type": "server_error", "param": None, "code": code}
    response = asr_request(client, diarize="true")
    assert (response.status_code, response.json()) == (status, {"detail": str(error)})


def test_diarization_needs_the_key(install):
    client, diarizer = install()
    assert openai_request(client, headers={}, response_format="diarized_json").status_code == 401
    assert asr_request(client, headers={}, diarize="true").status_code == 401
    assert diarizer.calls == []


def test_diarization_counts_towards_pending_requests(install, monkeypatch):
    class Full:
        def acquire(self, blocking):
            return False

    client, _ = install()
    monkeypatch.setattr(service, "pending_requests", Full())
    assert openai_request(client, response_format="diarized_json").status_code == 503
    assert asr_request(client, diarize="true").status_code == 503


def slow_stream(install, monkeypatch, diarizer):
    """A diarized stream whose result takes several keep-alive intervals; returns the comments and the events."""
    monkeypatch.setattr(api, "KEEP_ALIVE_SECONDS", 0.05)
    client, _ = install(diarizer)
    response = openai_request(client, response_format="diarized_json", stream="true")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache" and response.headers["x-accel-buffering"] == "no"
    blocks = [block for block in response.text.split("\n\n") if block]
    comments = [block for block in blocks if block == ": keep-alive"]
    assert blocks[: len(comments)] == comments
    return comments, [json.loads(block.removeprefix("data: ")) for block in blocks[len(comments) :]]


def test_slow_stream_is_kept_alive(install, monkeypatch):
    client, _ = install()
    fast = openai_request(client, response_format="diarized_json", stream="true").text
    assert "keep-alive" not in fast
    comments, events = slow_stream(install, monkeypatch, FakeDiarizer(delay=0.5))
    assert len(comments) >= 3
    assert events == [json.loads(line.removeprefix("data: ")) for line in fast.split("\n\n") if line]


@pytest.mark.parametrize(
    "error, message, code",
    [
        (DiarizationError("Speaker diarization failed"), "Speaker diarization failed", "diarization_failed"),
        (DiarizationTimeout("Speaker diarization timed out"), "Speaker diarization timed out", "diarization_timeout"),
        (RuntimeError("secret internals"), "Speaker diarization failed", "diarization_failed"),
    ],
)
def test_failures_after_the_stream_has_started(install, monkeypatch, caplog, error, message, code):
    comments, events = slow_stream(install, monkeypatch, FakeDiarizer(error=error, delay=0.3))
    assert comments
    assert events == [{"error": {"message": message, "type": "server_error", "param": None, "code": code}}]
    logged = [record for record in caplog.records if record.name == "tinyasr_diarize.api" and record.exc_info]
    assert [record.exc_info[1] for record in logged] == ([error] if type(error) is RuntimeError else [])


class EndlessDiarizer:
    """Runs until it is cancelled, and then takes a moment to stop."""

    stopped = False

    def diarize(self, audio, min_speakers=None, max_speakers=None, cancel=None):
        assert cancel.wait(10), "not cancelled"
        time.sleep(0.2)
        self.stopped = True
        raise DiarizationCancelled


def stream_and_disconnect(client, pending, after: int) -> list[bytes]:
    """Calls the app as the server does, and disconnects once `after` parts of the body have been sent."""
    request = client.build_request(
        "POST", "/v1/audio/transcriptions", headers=KEY, files={"file": ("talk.wav", AUDIO)},
        data={"model": "x", "response_format": "diarized_json", "stream": "true"},
    )  # fmt: skip
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/v1/audio/transcriptions", "raw_path": b"/v1/audio/transcriptions",
        "root_path": "", "query_string": b"", "client": ("test", 1), "server": ("test", 80),
        "headers": [(name.lower(), value) for name, value in request.headers.raw],
    }  # fmt: skip
    messages = [{"type": "http.request", "body": request.read(), "more_body": False}]
    chunks = []

    async def call():
        gone = asyncio.Event()
        if not after:
            gone.set()

        async def receive():
            if messages:
                return messages.pop()
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                assert not pending.acquire(blocking=False), "the request is no longer counted as pending"
                chunks.append(message["body"])
                if len(chunks) == after:
                    gone.set()

        await asyncio.wait_for(webservice.app(scope, receive, send), 10)

    asyncio.run(call())
    return chunks


@pytest.mark.parametrize("after", [0, 3], ids=["before-the-first-event", "while-waiting"])
def test_disconnect_stops_the_work_and_frees_the_slot(install, monkeypatch, caplog, after):
    monkeypatch.setattr(api, "KEEP_ALIVE_SECONDS", 0.05)
    pending = BoundedSemaphore(1)
    monkeypatch.setattr(service, "pending_requests", pending)
    diarizer = EndlessDiarizer()
    client, _ = install(diarizer)
    chunks = stream_and_disconnect(client, pending, after)
    assert chunks[:after] == [b": keep-alive\n\n"] * after
    assert diarizer.stopped, "the request ended before its work did"
    assert pending.acquire(blocking=False)
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
