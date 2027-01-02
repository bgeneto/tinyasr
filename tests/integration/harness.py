"""Runs the Compose stack under test and provides the audio and HTTP helpers of the integration tests."""

import atexit
import io
import json
import math
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import wave
from array import array
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = ROOT / "compose.yaml"
# TEST_DEVICE=cuda runs the tests on the GPU numbered TEST_GPU_ID
DEVICE = os.environ.get("TEST_DEVICE") or "cpu"
GPU_ID = os.environ.get("TEST_GPU_ID") or "0"
IMAGE = f"localhost/tinyasr-diarize:0.3.0-{DEVICE}"
MEMORY_LIMIT = (6 if DEVICE == "cuda" else 4) * 1024**3  # the default
PROJECT_PREFIX = "tinyasr-test-"
RATE = 16000

# --- Compose -----------------------------------------------------------------------------------------------------


def clean_environment() -> dict:
    """
    The environment without anything that would change the stack. Variables of the shell take precedence over an
    --env-file, so every variable that the Compose files mention is removed, as are Compose's own settings.
    """
    files = [COMPOSE_FILE, *(ROOT / "compose").glob("*.yaml")]
    names = set(re.findall(r"\$\{?([A-Za-z_]\w*)", "".join(file.read_text() for file in files)))
    return {key: value for key, value in os.environ.items() if key not in names and not key.startswith("COMPOSE_")}


def run(command: list, *, check: bool = True, timeout: float = 120, **options) -> subprocess.CompletedProcess:
    options.setdefault("env", clean_environment())
    if "input" not in options:
        options["stdin"] = subprocess.DEVNULL
    result = subprocess.run([str(part) for part in command], capture_output=True, timeout=timeout, **options)
    if check and result.returncode:
        raise RuntimeError(
            f"{' '.join(str(part) for part in command[:8])} ... exited with {result.returncode}:\n"
            f"{result.stderr.decode(errors='replace')[-4000:]}"
        )
    return result


def compose_command(project: str, env_file: Path, *arguments: str) -> list:
    # Naming the file also keeps override files out; --env-file replaces the repository's .env.
    return ["docker", "compose", "-p", project, "-f", COMPOSE_FILE, "--env-file", env_file, *arguments]


def _free_port() -> int:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return server.getsockname()[1]


class Stack:
    """One Compose project with its own name, port, API key and volume. down() removes all of it but the image."""

    image_built = False

    def __init__(self, settings: dict):
        self.project = PROJECT_PREFIX + secrets.token_hex(4)
        self.api_key = secrets.token_hex(32)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.stopped = False
        self._directory = Path(tempfile.mkdtemp(prefix=self.project + "-"))
        self._env_file = self._directory / "env"
        values = {"API_KEY": self.api_key, "HOST_PORT": str(self.port), "DEVICE": DEVICE, "GPU_ID": GPU_ID}
        values |= {"ASR_LANGUAGES": "en,pt", **settings}
        self._env_file.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
        atexit.register(self.down)

    def compose(self, *arguments: str, **options) -> subprocess.CompletedProcess:
        return run(compose_command(self.project, self._env_file, *arguments), **options)

    def up(self):
        if not Stack.image_built:
            self.compose("build", timeout=1800)
            Stack.image_built = True
        result = self.compose(
            "up", "-d", "--wait", "--wait-timeout", "600", "--no-build", check=False, timeout=900
        )
        if result.returncode:
            logs = self.compose("logs", "--no-color", "--tail", "200", check=False)
            output = (result.stderr + logs.stdout + logs.stderr).decode(errors="replace")
            raise RuntimeError(f"The stack did not start:\n{output.replace(self.api_key, '<API_KEY>')[-8000:]}")

    def down(self):
        if self.stopped:
            return
        # A session of its own, so that a second Ctrl-C does not interrupt the cleanup
        result = self.compose(
            "down", "-v", "--remove-orphans", "--timeout", "5", check=False, timeout=180, start_new_session=True
        )
        if result.returncode:
            print(f"Could not remove the stack {self.project}: {result.stderr.decode(errors='replace')}")
            return
        self.stopped = True
        shutil.rmtree(self._directory, ignore_errors=True)

    def client(self, **options) -> httpx.Client:
        options.setdefault("headers", {"Authorization": f"Bearer {self.api_key}"})
        options.setdefault("timeout", httpx.Timeout(600, connect=10))
        return httpx.Client(base_url=self.url, trust_env=False, **options)

    def container_id(self) -> str:
        return self.compose("ps", "-a", "-q", "tinyasr").stdout.decode().strip()

    def inspect(self) -> dict:
        return json.loads(run(["docker", "inspect", self.container_id()]).stdout)[0]

    def exec_python(self, code: str, check: bool = True) -> str:
        """Runs Python code in the service container, as the service's user."""
        return run(["docker", "exec", self.container_id(), "python3", "-c", code], check=check).stdout.decode()

    def logs(self, since: str | None = None) -> str:
        options = ["--since", since] if since else []
        result = run(["docker", "logs", *options, self.container_id()])
        return (result.stdout + result.stderr).decode(errors="replace")

    def wait_healthy(self, timeout: float = 120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{self.url}/health", timeout=5, trust_env=False).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise AssertionError(f"/health did not answer with 200 within {timeout:.0f}s")


class HealthProbe:
    """Calls /health over and over in the background and records the status and duration of every call."""

    def __init__(self, url: str, interval: float = 0.2):
        self.calls: list[tuple[int, float]] = []
        self._url = f"{url}/health"
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        with httpx.Client(timeout=10, trust_env=False) as client:
            while not self._stop.is_set():
                start = time.monotonic()
                try:
                    status = client.get(self._url).status_code
                except httpx.HTTPError:
                    status = 0
                self.calls.append((status, time.monotonic() - start))
                self._stop.wait(self._interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *error):
        self._stop.set()
        self._thread.join(15)

    @property
    def failed(self) -> int:
        return sum(status != 200 for status, _ in self.calls)

    @property
    def slowest(self) -> float:
        return max((seconds for _, seconds in self.calls), default=0.0)


# --- Audio -------------------------------------------------------------------------------------------------------


def make_wav(frames: bytes) -> bytes:
    """A 16 kHz mono 16-bit WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(frames)
    return buffer.getvalue()


def silence(seconds: float) -> bytes:
    return make_wav(bytes(2 * int(seconds * RATE)))


def tone_frames(seconds: float, frequency: float = 440) -> bytes:
    step = 2 * math.pi * frequency / RATE
    return array("h", (int(8000 * math.sin(step * index)) for index in range(int(seconds * RATE)))).tobytes()


def wav_frames(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (RATE, 1, 2), path.name
        return wav.readframes(wav.getnframes())


def wav_seconds(data: bytes) -> float:
    with wave.open(io.BytesIO(data), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def repeated_wav(paths: list[Path], seconds: float) -> bytes:
    """The recordings one after the other, over and over, cut to the given length."""
    frames = b"".join(wav_frames(path) for path in paths)
    size = 2 * int(seconds * RATE)
    return make_wav((frames * (size // len(frames) + 1))[:size])


# --- Requests and responses --------------------------------------------------------------------------------------


def transcribe(client: httpx.Client, audio: bytes, name: str = "audio.wav", **data) -> httpx.Response:
    """POST /v1/audio/transcriptions; list values become repeated fields."""
    return client.post(
        "/v1/audio/transcriptions", data={"model": "whisper-1", **data}, files={"file": (name, audio)}
    )


def asr(client: httpx.Client, audio: bytes, name: str = "audio.wav", **params) -> httpx.Response:
    return client.post("/asr", params=params, files={"audio_file": (name, audio)})


def ok(response: httpx.Response) -> httpx.Response:
    assert response.status_code == 200, f"{response.status_code}: {response.text[:1000]}"
    return response


def openai_error(response: httpx.Response, status: int) -> dict:
    """Checks the status and the shape of an OpenAI error, and returns the error."""
    assert response.status_code == status, f"{response.status_code}: {response.text[:1000]}"
    body = response.json()
    assert set(body) == {"error"}, body
    assert set(body["error"]) == {"message", "type", "param", "code"}, body
    assert body["error"]["message"], body
    return body["error"]


def sse_events(text: str) -> list[dict]:
    return [json.loads(line.removeprefix("data: ")) for line in text.splitlines() if line.startswith("data: ")]


def squash(text: str) -> str:
    """The text without any whitespace."""
    return "".join(text.split())


def words_of(text: str) -> str:
    """Lower case words without punctuation, to look for phrases."""
    return " ".join(re.findall(r"[\w']+", text.lower()))


_CUE_TIME = r"(?:(\d+):)?(\d\d):(\d\d)[.,](\d{3})"


def parse_cues(text: str, output: str) -> list[tuple[float, float, str]]:
    """Parses SRT or WebVTT into (start, end, text), checking the syntax on the way."""
    marker = "," if output == "srt" else "."
    if output == "vtt":
        assert text.startswith("WEBVTT\n\n"), text[:100]
        text = text.removeprefix("WEBVTT\n\n")
    cues = []
    for number, block in enumerate((block for block in text.split("\n\n") if block.strip()), start=1):
        lines = block.split("\n")
        if output == "srt":
            assert lines.pop(0) == str(number), block
        match = re.fullmatch(f"{_CUE_TIME} --> {_CUE_TIME}", lines[0])
        assert match and lines[0].count(marker) == 2, block
        parts = [int(part or 0) for part in match.groups()]
        start, end = (h * 3600 + m * 60 + s + ms / 1000 for h, m, s, ms in (parts[:4], parts[4:]))
        cues.append((start, end, "\n".join(lines[1:])))
    return cues
