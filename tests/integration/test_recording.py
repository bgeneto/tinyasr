"""
Diarization of a recording of your own, described in tests/recording.local.json (or the file that
TINYASR_TEST_RECORDING names); see tests/recording.example.json:

  path                the audio or video file; ~ is expanded, relative paths start at the repository
  language            the language spoken
  speakers            how many people speak
  same_speaker        pairs of times in seconds at which the same person is speaking
  different_speakers  pairs of times at which different people are speaking
  max_seconds         the longest the diarization may take
  max_memory_mb       the most memory the container may use (MiB); CUDA_MEMORY_MB more on the GPU

The recording is private: failures report times, labels and numbers only, never anything that was said.
"""

import json
import os
import time
from pathlib import Path

import pytest
from harness import DEVICE, ROOT, HealthProbe, squash

EXAMPLE = ROOT / "tests" / "recording.example.json"
SETTINGS = ROOT / "tests" / "recording.local.json"
# Host memory that the CUDA libraries take in the service and in the diarization process
CUDA_MEMORY_MB = 1000

_NUMBER = (int, float)
_FIELDS = {
    "path": str,
    "language": str,
    "speakers": int,
    "same_speaker": list,
    "different_speakers": list,
    "max_seconds": _NUMBER,
    "max_memory_mb": _NUMBER,
}


def check(condition, message: str):
    """Like assert, but shows nothing other than the message, which must not contain anything that was said."""
    if not condition:
        pytest.fail(message, pytrace=False)


def problems(settings) -> list[str]:
    """What is wrong with the settings of a recording."""
    if not isinstance(settings, dict):
        return ["not a JSON object"]
    found = [f"missing: {name}" for name in _FIELDS if name not in settings]
    found += [f"unknown: {name}" for name in settings if name not in _FIELDS]
    for name, kind in _FIELDS.items():
        value = settings.get(name)
        if name not in settings:
            continue
        if not isinstance(value, kind) or isinstance(value, bool):
            found.append(f"wrong type: {name}")
        elif kind is list:
            pairs_of_times = all(
                isinstance(pair, list) and len(pair) == 2 and all(isinstance(t, _NUMBER) and t >= 0 for t in pair)
                for pair in value
            )
            if not pairs_of_times:
                found.append(f"not a list of pairs of times: {name}")
        elif kind is not str and value <= 0:
            found.append(f"not positive: {name}")
    return found


def test_example_settings_are_valid():
    assert problems(json.loads(EXAMPLE.read_text())) == []


@pytest.fixture(scope="module")
def settings() -> dict:
    named = os.environ.get("TINYASR_TEST_RECORDING")
    file = Path(named).expanduser() if named else SETTINGS
    if not file.is_file():
        if named:
            pytest.skip("the file that TINYASR_TEST_RECORDING names does not exist")
        pytest.skip("no tests/recording.local.json; copy tests/recording.example.json and describe your recording")
    try:
        content = json.loads(file.read_text())
    except ValueError:
        pytest.fail("the recording settings are not valid JSON", pytrace=False)
    check(not problems(content), f"recording settings: {'; '.join(problems(content))}")
    return content


class Result:
    """What one diarization of the recording gave. Its representation leaves out what was said."""

    def __init__(self, **values):
        self.__dict__.update(values)

    def __repr__(self):
        return f"<diarization with {len(self.segments)} segments>"

    def speaker_at(self, seconds: float) -> str:
        """The speaker of the segment at that time, or of the nearest one within a second."""

        def distance(segment) -> float:
            return max(segment["start"] - seconds, seconds - segment["end"], 0)

        nearest = min(self.segments, key=distance, default=None)
        check(nearest is not None and distance(nearest) <= 1, f"nobody is speaking at {seconds}s")
        return nearest["speaker"]


@pytest.fixture(scope="module")
def result(settings, start_stack):
    """Transcribes and diarizes the recording once, on a stack of its own so that the memory use is its own."""
    path = Path(settings["path"]).expanduser()
    path = path if path.is_absolute() else ROOT / path
    check(path.is_file(), "the recording file does not exist")
    audio = path.read_bytes()
    # Always set, which also keeps this stack apart from those of other tests
    upload_limit = max(100, len(audio) // (1024 * 1024) + 10)
    stack = start_stack(ASR_LANGUAGES=settings["language"], MAX_UPLOAD_SIZE_MB=str(upload_limit))

    def post(client, response_format: str) -> dict:
        # The file name is logged by the service, so a neutral one is sent
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper-1", "language": settings["language"], "response_format": response_format},
            files={"file": (f"recording{path.suffix}", audio)},
            timeout=max(600, 2 * settings["max_seconds"]),
        )
        check(response.status_code == 200, f"the {response_format} request returned {response.status_code}")
        return response.json()

    try:
        try:
            with stack.client() as client:
                plain = post(client, "json")
                with HealthProbe(stack.url, interval=1) as health:
                    start = time.monotonic()
                    diarized = post(client, "diarized_json")
                    elapsed = time.monotonic() - start
            peak = int(stack.exec_python("print(open('/sys/fs/cgroup/memory.peak').read())"))
            state = stack.inspect()
        except Exception as error:
            # Tracebacks could show parts of responses
            pytest.fail(f"diarizing the recording failed with {type(error).__name__}", pytrace=False)
        yield Result(
            plain=plain["text"],
            text=diarized["text"],
            duration=diarized["duration"],
            segments=diarized["segments"],
            elapsed=elapsed,
            peak_mb=peak / (1024 * 1024),
            restarts=state["RestartCount"],
            health_calls=len(health.calls),
            health_failed=health.failed,
            health_slowest=health.slowest,
        )
    finally:
        stack.down()


@pytest.mark.recording
@pytest.mark.slow
class TestRecording:
    def test_speaker_count(self, settings, result):
        found = sorted({segment["speaker"] for segment in result.segments})
        check(len(found) == settings["speakers"], f"expected {settings['speakers']} speakers, found {found}")

    @pytest.mark.parametrize("expected", ["same_speaker", "different_speakers"])
    def test_who_speaks_when(self, settings, result, expected):
        wrong = []
        for first, second in settings[expected]:
            a, b = result.speaker_at(first), result.speaker_at(second)
            if (a == b) != (expected == "same_speaker"):
                wrong.append(f"{first}s is {a}, {second}s is {b}")
        check(not wrong, f"{expected}: {'; '.join(wrong)}")

    def test_segments_are_in_order(self, result):
        check(result.segments, "no segments")
        previous = 0.0
        for segment in result.segments:
            start, end = segment["start"], segment["end"]
            check(
                previous <= start <= end <= result.duration + 0.1,
                f"segment from {start}s to {end}s of {result.duration}s follows one starting at {previous}s",
            )
            previous = start

    def test_no_words_are_lost(self, result):
        check(result.plain.strip(), "the plain transcription is empty")
        check(result.text == result.plain, "the text differs from the plain transcription")
        joined = squash("".join(segment["text"] for segment in result.segments))
        full = squash(result.plain)
        check(joined == full, f"the segments have {len(joined)} characters, the transcript {len(full)}, or others")

    def test_time(self, settings, result):
        check(result.elapsed <= settings["max_seconds"], f"took {result.elapsed:.0f}s of {settings['max_seconds']}s")

    def test_memory(self, settings, result):
        check(result.restarts == 0, f"the container restarted {result.restarts} times")
        limit = settings["max_memory_mb"] + (CUDA_MEMORY_MB if DEVICE == "cuda" else 0)
        check(result.peak_mb <= limit, f"peak memory {result.peak_mb:.0f} MiB of {limit} MiB")

    def test_health_stays_responsive(self, result):
        check(result.health_calls, "/health was never called")
        check(not result.health_failed, f"{result.health_failed} of {result.health_calls} calls of /health failed")
        check(result.health_slowest < 1, f"/health took {result.health_slowest:.1f}s")
