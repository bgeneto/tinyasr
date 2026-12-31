"""Speaker diarization on public samples with a known number of speakers."""

import json
import re
import string
import time
from dataclasses import dataclass

import httpx2
import openai
import pytest
from harness import (
    asr,
    ok,
    openai_error,
    parse_cues,
    repeated_wav,
    silence,
    squash,
    sse_events,
    transcribe,
    wav_seconds,
)

# name: file, language, number of speakers
CASES = {
    "two-short": ("1-two-speakers-en.wav", "en", 2),
    "two-long": ("2-two-speakers-en.wav", "en", 2),
    "four-chinese": ("0-four-speakers-zh.wav", "zh-Hans", 4),
}
EVERY_CASE = ["two-short", "two-long", pytest.param("four-chinese", marks=pytest.mark.slow)]
SEGMENT_KEYS = {"type", "id", "start", "end", "text", "speaker"}


def letters(count: int) -> list[str]:
    return list(string.ascii_uppercase[:count])


def numbered(count: int) -> list[str]:
    return [f"SPEAKER_{index:02d}" for index in range(count)]


def in_order_of_appearance(speakers) -> list[str]:
    return list(dict.fromkeys(speakers))


@dataclass
class Case:
    stack: object
    audio: bytes
    language: str
    speakers: int
    diarized: dict
    plain: str

    def post(self, **data):
        with self.stack.client() as client:
            return transcribe(client, self.audio, language=self.language, **data)

    def asr(self, **params):
        with self.stack.client() as client:
            return asr(client, self.audio, language=self.language, **params)


@pytest.fixture(scope="module")
def chinese_stack(start_stack):
    stack = start_stack(ASR_LANGUAGES="zh-Hans")
    yield stack
    stack.down()


@pytest.fixture(scope="module")
def cases(request, sample):
    """cases(name) diarizes a sample once and remembers the result."""
    done: dict[str, Case] = {}

    def get(name: str) -> Case:
        if name not in done:
            file, language, speakers = CASES[name]
            audio = sample(file).read_bytes()
            stack = request.getfixturevalue("chinese_stack" if language == "zh-Hans" else "stack")
            case = Case(stack, audio, language, speakers, {}, "")
            case.plain = ok(case.post()).json()["text"]
            case.diarized = ok(case.post(response_format="diarized_json")).json()
            done[name] = case
        return done[name]

    return get


@pytest.fixture(params=EVERY_CASE)
def case(request, cases) -> Case:
    return cases(request.param)


def assert_consistent(body: dict, plain: str, duration: float) -> list[str]:
    """Checks the format of a diarized_json response and returns the speakers in order of appearance."""
    assert set(body) == {"task", "duration", "text", "segments", "usage"}
    assert body["task"] == "transcribe"
    assert body["duration"] == pytest.approx(duration, abs=0.1)
    assert body["usage"]["type"] == "duration" and isinstance(body["usage"]["seconds"], int)
    assert body["usage"]["seconds"] in (int(duration), int(duration) + 1)
    assert body["text"] == plain
    segments = body["segments"]
    assert segments
    assert all(set(segment) == SEGMENT_KEYS for segment in segments), segments
    assert {segment["type"] for segment in segments} == {"transcript.text.segment"}
    assert [segment["id"] for segment in segments] == [f"seg_{number:03d}" for number in range(1, len(segments) + 1)]
    times = [(segment["start"], segment["end"]) for segment in segments]
    assert all(0 <= start <= end <= duration + 0.1 for start, end in times), times
    assert [start for start, _ in times] == sorted(start for start, _ in times), times
    assert all(segment["text"] and segment["text"] == segment["text"].strip() for segment in segments), segments
    assert squash("".join(segment["text"] for segment in segments)) == squash(plain)
    speakers = in_order_of_appearance(segment["speaker"] for segment in segments)
    assert speakers == letters(len(speakers))
    return speakers


def test_diarized_json(case):
    assert case.plain
    speakers = assert_consistent(case.diarized, case.plain, wav_seconds(case.audio))
    assert speakers == letters(case.speakers)


def test_stream_matches(case):
    response = ok(case.post(response_format="diarized_json", stream="true"))
    assert response.headers["content-type"].startswith("text/event-stream")
    *segments, done = sse_events(response.text)
    assert segments == case.diarized["segments"]
    assert done == {"type": "transcript.text.done", "text": case.diarized["text"], "usage": case.diarized["usage"]}


@pytest.mark.parametrize("words", [False, True], ids=["segments", "words"])
def test_asr_json(case, words):
    params = {"output": "json", "word_timestamps": str(words).lower()}
    body = ok(case.asr(diarize="true", **params)).json()
    plain = ok(case.asr(**params)).json()
    assert "speaker" not in json.dumps(plain)
    assert body["text"] == plain["text"]
    speakers = [segment["speaker"] for segment in body["segments"]]
    assert in_order_of_appearance(speakers) == numbered(case.speakers)
    # The same turns as in diarized_json
    mapping = dict(zip(letters(26), numbered(26), strict=True))
    assert speakers == [mapping[segment["speaker"]] for segment in case.diarized["segments"]]
    assert squash("".join(segment["text"] for segment in body["segments"])) == squash(plain["text"])
    if words:
        assert {word["speaker"] for word in body["words"]} <= set(speakers)
        assert [(word["word"], word["start"], word["end"]) for word in body["words"]] == [
            (word["word"], word["start"], word["end"]) for word in plain["words"]
        ]
    else:
        assert "words" not in body


@pytest.mark.parametrize("output", ["txt", "srt", "vtt", "tsv"])
def test_asr_text_formats(case, output):
    response = ok(case.asr(diarize="true", output=output))
    if output == "txt":
        entries = [line for line in response.text.split("\n") if line.strip()]
    elif output == "tsv":
        header, *rows = response.text.splitlines()
        assert header == "start\tend\ttext"
        entries = [row.split("\t")[2] for row in rows]
    else:
        cues = parse_cues(response.text, output)
        assert [start for start, _, _ in cues] == sorted(start for start, _, _ in cues)
        entries = [text for _, _, text in cues]
    matches = [re.fullmatch(r"\[(SPEAKER_\d\d)\]: (.+)", entry, re.DOTALL) for entry in entries]
    assert entries and all(matches), entries
    assert in_order_of_appearance(match[1] for match in matches) == numbered(case.speakers)
    assert squash("".join(match[2] for match in matches)) == squash(case.plain)


@pytest.mark.parametrize(
    "name,limits,expected",
    [
        pytest.param("two-long", {"min_speakers": 1, "max_speakers": 1}, 1, id="exactly-1-of-2"),
        pytest.param("two-long", {"min_speakers": 3, "max_speakers": 3}, 3, id="exactly-3-of-2"),
        pytest.param("two-long", {"max_speakers": 1}, 1, id="at-most-1-of-2"),
        pytest.param("two-long", {"min_speakers": 3}, 3, id="at-least-3-of-2"),
        pytest.param("two-long", {"min_speakers": 1, "max_speakers": 6}, 2, id="1-to-6-of-2"),
        pytest.param("four-chinese", {"min_speakers": 2, "max_speakers": 2}, 2, id="exactly-2-of-4",
                     marks=pytest.mark.slow),
        pytest.param("four-chinese", {"max_speakers": 3}, 3, id="at-most-3-of-4", marks=pytest.mark.slow),
    ],
)  # fmt: skip
def test_speaker_limits(cases, name, limits, expected):
    case = cases(name)
    body = ok(case.post(response_format="diarized_json", **limits)).json()
    assert assert_consistent(body, case.plain, wav_seconds(case.audio)) == letters(expected)
    segments = ok(case.asr(diarize="true", output="json", **limits)).json()["segments"]
    assert in_order_of_appearance(segment["speaker"] for segment in segments) == numbered(expected)


def test_sherpa_engine(cases, sherpa_stack):
    case = cases("two-long")
    with sherpa_stack.client() as client:
        body = ok(transcribe(client, case.audio, response_format="diarized_json", language="en")).json()
        plain = ok(transcribe(client, case.audio, language="en")).json()["text"]
    assert assert_consistent(body, plain, wav_seconds(case.audio)) == letters(2)


def test_contradicting_limits(api, jfk):
    limits = {"min_speakers": 3, "max_speakers": 2}
    for data in ({}, {"stream": "true"}):
        response = transcribe(api, jfk, "jfk.flac", response_format="diarized_json", **limits, **data)
        assert openai_error(response, 400)["param"] == "min_speakers"
    response = asr(api, jfk, "jfk.flac", diarize="true", **limits)
    assert response.status_code == 422 and response.json()["detail"]


def test_silence(api):
    audio = silence(3)
    body = ok(transcribe(api, audio, response_format="diarized_json")).json()
    assert body["text"] == "" and body["segments"] == [] and body["duration"] == pytest.approx(3)
    *segments, done = sse_events(ok(transcribe(api, audio, response_format="diarized_json", stream="true")).text)
    assert segments == [] and done["type"] == "transcript.text.done" and done["text"] == ""
    body = ok(asr(api, audio, diarize="true", output="json")).json()
    assert body["text"] == "" and body["segments"] == []


def test_undecodable_file(api):
    openai_error(transcribe(api, b"not audio" * 100, response_format="diarized_json"), 400)
    assert asr(api, b"not audio" * 100, diarize="true").status_code == 400


def test_unsupported_language(api, jfk):
    response = transcribe(api, jfk, "jfk.flac", response_format="diarized_json", language="xx")
    assert openai_error(response, 400)["param"] == "language"
    assert asr(api, jfk, "jfk.flac", diarize="true", language="xx").status_code == 422


@pytest.mark.parametrize("data", [{}, {"stream": "true"}], ids=["whole", "stream"])
def test_disabled(restricted_api, jfk, data):
    response = transcribe(restricted_api, jfk, "jfk.flac", response_format="diarized_json", **data)
    assert openai_error(response, 400)["code"] == "diarization_disabled"
    response = asr(restricted_api, jfk, "jfk.flac", diarize="true")
    assert response.status_code == 422 and response.json()["detail"]
    assert ok(transcribe(restricted_api, jfk, "jfk.flac", **data))
    assert ok(asr(restricted_api, jfk, "jfk.flac", diarize="false"))


def test_openai_client(cases):
    case = cases("two-short")
    with openai.OpenAI(
        base_url=f"{case.stack.url}/v1",
        api_key=case.stack.api_key,
        max_retries=0,
        http_client=httpx2.Client(trust_env=False, timeout=600),
    ) as client:
        options = {
            "model": "whisper-1",
            "file": ("a.wav", case.audio),
            "language": case.language,
            "response_format": "diarized_json",
        }
        result = client.audio.transcriptions.create(**options)
        assert result.text == case.plain
        assert [(segment.speaker, segment.text) for segment in result.segments] == [
            (segment["speaker"], segment["text"]) for segment in case.diarized["segments"]
        ]
        *segments, done = client.audio.transcriptions.create(**options, stream=True)
        assert {event.type for event in segments} == {"transcript.text.segment"}
        assert [event.speaker for event in segments] == [segment["speaker"] for segment in case.diarized["segments"]]
        assert done.type == "transcript.text.done" and done.text == case.plain
        forced = client.audio.transcriptions.create(**options, extra_body={"min_speakers": 1, "max_speakers": 1})
        assert {segment.speaker for segment in forced.segments} == {"A"}


@pytest.mark.slow
def test_long_stream_is_kept_alive(sherpa_stack, sample):
    """Proxies drop a response that sends nothing for a couple of minutes, so a long diarization sends comments."""
    files = [sample("1-two-speakers-en.wav"), sample("2-two-speakers-en.wav")]
    audio = repeated_wav(files, 240)  # long enough to take more than one keep-alive interval
    options = {"response_format": "diarized_json", "language": "en"}
    with sherpa_stack.client() as client:
        plain = ok(transcribe(client, audio, **options)).json()
        data = {"model": "whisper-1", "stream": "true", **options}
        start = time.monotonic()
        with client.stream("POST", "/v1/audio/transcriptions", data=data, files={"file": ("a.wav", audio)}) as response:
            chunks = response.iter_raw()
            first = next(chunks)
            first_byte = time.monotonic() - start
            text = (first + b"".join(chunks)).decode()
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache" and response.headers["x-accel-buffering"] == "no"
    assert first_byte < 13, f"the first byte took {first_byte:.1f}s"
    assert ": keep-alive" in text.splitlines(), text[:200]
    *segments, done = sse_events(text)
    assert segments == plain["segments"]
    assert done == {"type": "transcript.text.done", "text": plain["text"], "usage": plain["usage"]}

    # The official client ignores the comments
    with openai.OpenAI(
        base_url=f"{sherpa_stack.url}/v1",
        api_key=sherpa_stack.api_key,
        max_retries=0,
        http_client=httpx2.Client(trust_env=False, timeout=600),
    ) as client:
        start = time.monotonic()
        stream = client.audio.transcriptions.create(
            model="whisper-1", file=("a.wav", audio), stream=True, **options
        )  # fmt: skip
        *segments, done = stream
        assert time.monotonic() - start > 11, "too fast to have had comments"
    assert [(event.speaker, event.text) for event in segments] == [
        (segment["speaker"], segment["text"]) for segment in plain["segments"]
    ]
    assert done.type == "transcript.text.done" and done.text == plain["text"]
