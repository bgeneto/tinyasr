"""The API without diarization, which must behave as that of the upstream service."""

import base64
import json

import httpx
import httpx2
import openai
import pytest
from harness import (
    asr,
    ok,
    openai_error,
    parse_cues,
    silence,
    squash,
    sse_events,
    tone_frames,
    transcribe,
    words_of,
)

PHRASE = "ask not what your country can do for you"
USAGE = {"type": "duration", "seconds": 11}
ASR_MEDIA_TYPES = {
    "txt": "text/plain",
    "vtt": "text/vtt",
    "srt": "application/x-subrip",
    "tsv": "text/tab-separated-values",
    "json": "application/json",
}
VERBOSE_SEGMENT_KEYS = {
    "id", "start", "end", "text", "seek", "tokens", "temperature", "avg_logprob", "compression_ratio", "no_speech_prob"
}  # fmt: skip


@pytest.fixture(scope="module")
def text(api, jfk) -> str:
    """The transcript of the sample."""
    return ok(transcribe(api, jfk, "jfk.flac")).json()["text"]


def assert_ordered(times: list[tuple[float, float]], duration: float):
    assert times, "nothing was recognized"
    assert all(0 <= start <= end <= duration + 0.1 for start, end in times), times
    assert [start for start, _ in times] == sorted(start for start, _ in times), times


def test_health_needs_no_key(stack):
    response = httpx.get(f"{stack.url}/health", trust_env=False)
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_list_and_retrieve_models(api):
    models = ok(api.get("/v1/models")).json()
    assert models["object"] == "list"
    assert [model["id"] for model in models["data"]] == ["whisper-1", "tinyasr"]
    for model in models["data"]:
        assert ok(api.get(f"/v1/models/{model['id']}")).json() == model


def test_unknown_model(api):
    error = openai_error(api.get("/v1/models/gpt-9"), 404)
    assert error["code"] == "model_not_found" and error["param"] == "model"


def test_json(api, jfk, text):
    assert PHRASE in words_of(text)
    assert ok(transcribe(api, jfk, "jfk.flac", response_format="json")).json() == {"text": text, "usage": USAGE}


def test_text(api, jfk, text):
    response = ok(transcribe(api, jfk, "jfk.flac", response_format="text"))
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == text + "\n"


@pytest.mark.parametrize("output", ["srt", "vtt"])
def test_subtitles(api, jfk, text, output):
    response = ok(transcribe(api, jfk, "jfk.flac", response_format=output))
    assert response.headers["content-type"].startswith("text/plain")
    cues = parse_cues(response.text, output)
    assert_ordered([(start, end) for start, end, _ in cues], 11)
    assert squash("".join(cue for _, _, cue in cues)) == squash(text)


@pytest.mark.parametrize("granularities", [None, ["segment"], ["word"], ["segment", "word"]])
def test_verbose_json(api, jfk, text, granularities):
    data = {"timestamp_granularities[]": granularities} if granularities else {}
    body = ok(transcribe(api, jfk, "jfk.flac", response_format="verbose_json", **data)).json()
    wanted = granularities or ["segment"]
    expected = {"task", "language", "duration", "text", "usage"} | {f"{item}s" for item in wanted}
    assert set(body) == expected
    assert (body["task"], body["language"], body["text"], body["usage"]) == ("transcribe", "english", text, USAGE)
    assert body["duration"] == pytest.approx(11, abs=0.1)
    if "segment" in wanted:
        assert all(set(segment) == VERBOSE_SEGMENT_KEYS for segment in body["segments"])
        assert [segment["id"] for segment in body["segments"]] == list(range(len(body["segments"])))
        assert_ordered([(segment["start"], segment["end"]) for segment in body["segments"]], 11)
        assert squash("".join(segment["text"] for segment in body["segments"])) == squash(text)
    if "word" in wanted:
        assert all(set(word) == {"word", "start", "end"} for word in body["words"])
        assert_ordered([(word["start"], word["end"]) for word in body["words"]], 11)
        assert squash("".join(word["word"] for word in body["words"])) == squash(text)


def test_streaming(api, jfk, text):
    response = ok(transcribe(api, jfk, "jfk.flac", stream="true"))
    assert response.headers["content-type"].startswith("text/event-stream")
    *deltas, done = sse_events(response.text)
    assert deltas and {event["type"] for event in deltas} == {"transcript.text.delta"}
    assert done == {"type": "transcript.text.done", "text": text, "usage": USAGE}
    assert "".join(event["delta"] for event in deltas).strip() == text


@pytest.mark.parametrize("language", ["en", "english", "en-US"])
def test_named_language(api, jfk, text, language):
    body = ok(transcribe(api, jfk, "jfk.flac", language=language, response_format="verbose_json")).json()
    assert body["language"] == "english" and body["text"] == text


def test_named_language_overrides_detection(api, jfk):
    body = ok(transcribe(api, jfk, "jfk.flac", language="pt", response_format="verbose_json")).json()
    assert body["language"] == "portuguese"


@pytest.mark.parametrize("language", ["de", "xx"])
def test_unsupported_language(api, jfk, language):
    # German exists, but is not among ASR_LANGUAGES=en,pt
    error = openai_error(transcribe(api, jfk, "jfk.flac", language=language), 400)
    assert error["param"] == "language" and error["code"] == "unsupported_language"
    response = asr(api, jfk, "jfk.flac", language=language)
    assert response.status_code == 422 and "detail" in response.json()


def test_undecodable_file(api):
    error = openai_error(transcribe(api, b"not audio" * 100, "notes.txt"), 400)
    assert error["message"].startswith("Could not decode the audio")
    response = asr(api, b"not audio" * 100, "notes.txt")
    assert response.status_code == 400 and response.json()["detail"].startswith("Could not decode the audio")


def test_missing_file(api):
    error = openai_error(api.post("/v1/audio/transcriptions", data={"model": "whisper-1"}), 400)
    assert error["param"] == "file"
    assert api.post("/asr").status_code == 422


@pytest.mark.parametrize(
    "data,param",
    [({"response_format": "docx"}, "response_format"), ({"timestamp_granularities[]": ["phrase"]}, None)],
)
def test_invalid_field(api, jfk, data, param):
    error = openai_error(transcribe(api, jfk, "jfk.flac", **data), 400)
    assert error["type"] == "invalid_request_error"
    if param:
        assert error["param"] == param


def test_silence_gives_empty_text(api):
    audio = silence(3)
    assert ok(transcribe(api, audio)).json() == {"text": "", "usage": {"type": "duration", "seconds": 3}}
    assert ok(transcribe(api, audio, stream="true")).text.count("transcript.text.delta") == 0
    assert ok(asr(api, audio)).text == "\n"
    body = ok(asr(api, audio, output="json")).json()
    assert body["text"] == "" and body["segments"] == []


@pytest.mark.parametrize("output", ASR_MEDIA_TYPES)
def test_asr_formats(api, jfk, text, output):
    response = ok(asr(api, jfk, "jfk.flac", output=output))
    assert response.headers["content-type"].split(";")[0] == ASR_MEDIA_TYPES[output]
    assert response.headers["content-disposition"] == f'attachment; filename="jfk.flac.{output}"'
    assert response.headers["asr-engine"] == "tinyasr"
    if output == "txt":
        assert response.text == text + "\n"
    elif output == "json":
        body = response.json()
        assert body["task"] == "transcribe" and body["language"] == "english" and body["text"] == text
        assert "words" not in body
        assert all(set(segment) == VERBOSE_SEGMENT_KEYS for segment in body["segments"])
    elif output == "tsv":
        header, *rows = response.text.splitlines()
        assert header == "start\tend\ttext"
        assert squash("".join(row.split("\t")[2] for row in rows)) == squash(text)
    else:
        assert squash("".join(cue for _, _, cue in parse_cues(response.text, output))) == squash(text)


def test_asr_word_timestamps(api, jfk, text):
    words = ok(asr(api, jfk, "jfk.flac", output="json", word_timestamps="true")).json()["words"]
    assert all(set(word) == {"word", "start", "end"} for word in words)
    assert squash("".join(word["word"] for word in words)) == squash(text)


def test_asr_raw_pcm(api):
    body = ok(asr(api, tone_frames(2), "tone.pcm", encode="false", output="json")).json()
    assert body["duration"] == pytest.approx(2)


def test_asr_diarize_false_changes_nothing(api, jfk):
    plain = ok(asr(api, jfk, "jfk.flac", output="json", word_timestamps="true")).json()
    assert ok(asr(api, jfk, "jfk.flac", output="json", word_timestamps="true", diarize="false")).json() == plain
    assert "speaker" not in json.dumps(plain)


@pytest.mark.parametrize("query", [{"output": "docx"}, {"task": "translate"}])
def test_asr_rejects_invalid_parameters(api, jfk, query):
    response = asr(api, jfk, "jfk.flac", **query)
    assert response.status_code == 422 and "detail" in response.json()


def test_detect_language(api, jfk):
    body = ok(api.post("/detect-language", files={"audio_file": ("jfk.flac", jfk)})).json()
    assert set(body) == {"detected_language", "language_code", "confidence"}
    assert body["detected_language"] == "english" and body["language_code"] == "en"
    assert 0.5 < body["confidence"] <= 1


def mcp(api, method: str, params: dict | None = None) -> dict:
    """One JSON-RPC request to the stateless MCP endpoint, which may answer with JSON or with server-sent events."""
    request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    response = ok(api.post("/mcp", json=request, headers={"Accept": "application/json, text/event-stream"}))
    if response.headers["content-type"].startswith("text/event-stream"):
        body = next(event for event in sse_events(response.text) if event.get("id") == 1)
    else:
        body = response.json()
    assert "result" in body, body
    return body["result"]


def test_mcp_tools_list(api):
    tools = {tool["name"] for tool in mcp(api, "tools/list")["tools"]}
    assert {"transcribe", "detect_language", "list_languages"} <= tools


def test_mcp_transcribe_data_uri(api, jfk):
    uri = "data:audio/flac;base64," + base64.b64encode(jfk).decode()
    result = mcp(api, "tools/call", {"name": "transcribe", "arguments": {"audio": uri}})
    assert not result.get("isError"), result
    assert result["structuredContent"]["language"] == "en"
    assert PHRASE in words_of(result["structuredContent"]["text"])


def test_docs(api):
    page = ok(api.get("/docs")).text
    assert "swagger-ui" in page
    for asset in ("/assets/swagger-ui.css", "/assets/swagger-ui-bundle.js"):
        assert asset in page
        assert ok(api.get(asset)).content


def test_openapi_lists_each_path_once(api):
    def unique_keys(pairs):
        keys = [key for key, _ in pairs]
        assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
        return dict(pairs)

    schema = json.loads(ok(api.get("/openapi.json")).text, object_pairs_hook=unique_keys)
    assert set(schema["paths"]) == {
        "/v1/models", "/v1/models/{model_id}", "/v1/audio/transcriptions", "/asr", "/detect-language"
    }  # fmt: skip
    operations = [operation["operationId"] for path in schema["paths"].values() for operation in path.values()]
    assert len(operations) == len(set(operations)), operations


@pytest.fixture(scope="module")
def client(stack):
    """The official OpenAI client."""
    with openai.OpenAI(
        base_url=f"{stack.url}/v1",
        api_key=stack.api_key,
        max_retries=0,
        http_client=httpx2.Client(trust_env=False, timeout=600),
    ) as client:
        yield client


def test_openai_client(client, jfk, text):
    file = ("jfk.flac", jfk)
    assert client.audio.transcriptions.create(model="whisper-1", file=file).text == text
    verbose = client.audio.transcriptions.create(
        model="whisper-1", file=file, response_format="verbose_json", timestamp_granularities=["word"]
    )
    assert verbose.language == "english" and verbose.words
    assert [model.id for model in client.models.list()] == ["whisper-1", "tinyasr"]


def test_openai_client_streaming(client, jfk, text):
    events = list(client.audio.transcriptions.create(model="whisper-1", file=("jfk.flac", jfk), stream=True))
    assert events[-1].type == "transcript.text.done" and events[-1].text == text
    assert "".join(event.delta for event in events[:-1]).strip() == text


def test_openai_client_error(client, jfk):
    with pytest.raises(openai.BadRequestError) as error:
        client.audio.transcriptions.create(model="whisper-1", file=("jfk.flac", jfk), language="xx")
    assert error.value.code == "unsupported_language"
