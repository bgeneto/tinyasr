"""Limits, and recovery from things going wrong."""

import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import pytest
from harness import (
    DEVICE,
    GPU_ID,
    MEMORY_LIMIT,
    HealthProbe,
    asr,
    ok,
    openai_error,
    repeated_wav,
    run,
    silence,
    transcribe,
)

MB = 1024 * 1024
GPU_OPTIONS = ["--gpus", f"device={GPU_ID}"] if DEVICE == "cuda" else []


def speech(sample, seconds: float) -> bytes:
    return repeated_wav([sample("1-two-speakers-en.wav"), sample("2-two-speakers-en.wav")], seconds)


@pytest.mark.parametrize("path,field", [("/v1/audio/transcriptions", "file"), ("/asr", "audio_file")])
def test_oversized_upload_is_rejected(restricted_api, path, field):
    response = restricted_api.post(path, data={"model": "whisper-1"}, files={field: ("big.wav", bytes(21 * MB))})
    assert response.status_code == 413, response.text
    ok(transcribe(restricted_api, silence(1)))


def test_too_many_pending_requests(restricted_stack, sample):
    """With MAX_PENDING_REQUESTS=1, requests arriving together are turned away with 503, and the others succeed."""
    audio = speech(sample, 30)  # under 1 MB, so that uploads stay in memory rather than filling the small /tmp
    parallel = 8

    def send(path: str, barrier: Barrier) -> tuple[str, httpx.Response]:
        with restricted_stack.client() as client:
            barrier.wait()
            return path, transcribe(client, audio) if path.startswith("/v1") else asr(client, audio)

    paths = ["/v1/audio/transcriptions", "/asr"] * (parallel // 2)
    rejected = {}
    with ThreadPoolExecutor(parallel) as pool:
        for _ in range(5):  # which requests overlap is up to the scheduler
            barrier = Barrier(parallel)
            responses = list(pool.map(send, paths, [barrier] * parallel))
            assert {response.status_code for _, response in responses} <= {200, 503}
            assert any(response.status_code == 200 for _, response in responses)
            rejected.update({path: response for path, response in responses if response.status_code == 503})
            if len(rejected) == 2:
                break
    assert rejected, "no request got 503"
    if "/v1/audio/transcriptions" in rejected:
        assert openai_error(rejected["/v1/audio/transcriptions"], 503)["type"] == "server_error"
    if "/asr" in rejected:
        assert rejected["/asr"].json()["detail"]
    with restricted_stack.client() as client:
        ok(transcribe(client, audio))


def test_recovers_from_a_full_tmp(restricted_stack, restricted_api):
    """An upload within the size limit but larger than /tmp fails; the space is free again afterwards."""
    try:
        status = transcribe(restricted_api, silence(12 * MB / 32000)).status_code
    except httpx.TransportError:  # the connection may be closed before the upload is complete
        status = None
    assert status is None or 400 <= status < 600, status
    ok(transcribe(restricted_api, silence(1)))
    # Larger than what is kept in memory, so this one is written to /tmp
    ok(transcribe(restricted_api, silence(3 * MB / 32000)))
    used = int(restricted_stack.exec_python("import shutil; print(shutil.disk_usage('/tmp').used)"))
    assert used < MB, f"{used} bytes are still used in /tmp"
    assert restricted_stack.inspect()["RestartCount"] == 0


@pytest.mark.slow
def test_repeated_requests_do_not_run_out_of_processes(stack, sample):
    """Threads that requests leave behind must not add up to the PID limit, which stops or hangs a diarization."""
    audio = sample("1-two-speakers-en.wav").read_bytes()
    with stack.client(timeout=60) as client:  # each takes about a second; a hung one should not stall the tests
        for number in range(1, 21):
            try:
                response = transcribe(client, audio, response_format="diarized_json", language="en")
            except httpx.TimeoutException:
                pytest.fail(f"diarization {number} of 20 did not finish within 60s", pytrace=False)
            assert response.status_code == 200, f"request {number} of 20: {response.status_code} {response.text}"


def test_threads_stay_far_below_the_process_limit(stack, sample):
    """Decoding leaves threads behind until garbage collection, and hitting the limit hangs the diarization library."""
    audio = sample("2-two-speakers-en.wav").read_bytes()
    limit = stack.inspect()["HostConfig"]["PidsLimit"]
    with stack.client() as client, ThreadPoolExecutor(4) as pool:  # as many at once as MAX_PENDING_REQUESTS allows
        for response in pool.map(lambda _: transcribe(client, audio, language="en"), range(60)):
            ok(response)
    peak = int(stack.exec_python("print(open('/sys/fs/cgroup/pids.peak').read())"))
    assert peak < limit / 2, f"{peak} threads and processes at the peak, of {limit} allowed"


@pytest.mark.slow
def test_responsive_during_diarization(sherpa_stack, jfk, sample):
    audio = speech(sample, 150)

    def diarize() -> tuple[httpx.Response, float]:
        with sherpa_stack.client() as client:
            response = transcribe(client, audio, response_format="diarized_json", language="en")
        return response, time.monotonic()

    with ThreadPoolExecutor(1) as pool, HealthProbe(sherpa_stack.url) as health, sherpa_stack.client() as other:
        start = time.monotonic()
        diarization = pool.submit(diarize)
        time.sleep(2)  # until the upload is read and the diarization running
        ok(transcribe(other, jfk, "jfk.flac"))
        other_finished = time.monotonic()
        response, finished = diarization.result()
    ok(response)
    assert finished - start > 4, "the diarization was too short to tell anything"
    assert other_finished < finished, "another transcription had to wait for the diarization"
    assert not health.failed, f"{health.failed} of {len(health.calls)} calls of /health failed"
    assert health.slowest < 1, f"/health took {health.slowest:.1f}s"


CACHE_FILES = """
import json, os
files = []
for directory, _, names in os.walk("/cache"):
    for name in names:
        status = os.lstat(os.path.join(directory, name))
        files.append([os.path.join(directory, name), status.st_size, status.st_mtime_ns, status.st_ino])
print(json.dumps(sorted(files)))
"""

# Diarization workers and zombies. The pattern does not match this program's own command line.
WORKERS = """
import os
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            state = stat.read().rsplit(")", 1)[1].split()[0]
        with open(f"/proc/{pid}/cmdline", "rb") as cmdline:
            worker = b"-m\\0tinyasr_diarize.worker" in cmdline.read()
    except OSError:
        continue
    if worker or state == "Z":
        print(pid)
"""


@pytest.fixture(scope="module")
def single_stack(start_stack):
    """Only one request at a time, and an engine that is slow enough to be interrupted."""
    stack = start_stack(ASR_LANGUAGES="en", MAX_PENDING_REQUESTS="1", DIARIZATION_ENGINE="sherpa")
    yield stack
    stack.down()


@pytest.mark.slow
def test_disconnect_stops_the_diarization(single_stack, jfk, sample):
    audio = speech(sample, 600)  # enough to be still diarizing well after the first comment
    data = {"model": "whisper-1", "response_format": "diarized_json", "language": "en", "stream": "true"}

    def workers() -> list[str]:
        return single_stack.exec_python(WORKERS).split()

    with single_stack.client() as other, HealthProbe(single_stack.url) as health:
        with single_stack.client() as client:
            files = {"file": ("a.wav", audio)}
            with client.stream("POST", "/v1/audio/transcriptions", data=data, files=files) as response:
                assert response.status_code == 200
                deadline = time.monotonic() + 180
                while not workers():
                    assert time.monotonic() < deadline, "no worker process appeared"
                    time.sleep(0.2)
                assert transcribe(other, jfk, "jfk.flac").status_code == 503
                assert workers(), "the diarization ended before the client left"
        # The connection is closed now, in the middle of the response
        disconnected = time.monotonic()
        while workers() or transcribe(other, jfk, "jfk.flac").status_code != 200:
            assert time.monotonic() - disconnected < 15, f"still busy, workers: {workers()}"
            time.sleep(0.5)
    assert not health.failed, f"{health.failed} of {len(health.calls)} calls of /health failed"
    logs = single_stack.logs()
    assert "Diarization cancelled" in logs
    assert "Traceback" not in logs and " ERROR " not in logs, logs[-4000:]


# The service is the child of the init process that Compose adds
KILL_SERVER = """
import os, signal
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            parent = stat.read().rsplit(")", 1)[1].split()[1]
    except OSError:
        continue
    if parent == "1":
        os.kill(int(pid), signal.SIGKILL)
"""


@pytest.mark.slow
def test_restarts_after_a_crash_without_downloading_again(stack, api, jfk):
    ok(transcribe(api, jfk, "jfk.flac"))
    files = json.loads(stack.exec_python(CACHE_FILES))
    assert files, "no models in the cache"
    restarts = stack.inspect()["RestartCount"]
    stack.exec_python(KILL_SERVER, check=False)  # the container may stop before the command reports back

    deadline = time.monotonic() + 60
    while (state := stack.inspect())["RestartCount"] == restarts:
        assert time.monotonic() < deadline, "the container was not restarted"
        time.sleep(0.5)
    stack.wait_healthy()
    with stack.client() as client:  # the old connections are gone
        ok(transcribe(client, jfk, "jfk.flac"))
    assert json.loads(stack.exec_python(CACHE_FILES)) == files
    assert "Downloading" not in stack.logs(since=state["State"]["StartedAt"])


# Sends the audio on stdin to the service of the same container
REQUEST_INSIDE = """
import sys, urllib.request
boundary = "boundary-of-the-offline-test"
body = b""
for name, value in {"model": "whisper-1", "response_format": sys.argv[1], "language": "en"}.items():
    body += f'--{boundary}\\r\\nContent-Disposition: form-data; name="{name}"\\r\\n\\r\\n{value}\\r\\n'.encode()
body += f'--{boundary}\\r\\nContent-Disposition: form-data; name="file"; filename="a"\\r\\n\\r\\n'.encode()
body += sys.stdin.buffer.read() + f"\\r\\n--{boundary}--\\r\\n".encode()
request = urllib.request.Request("http://localhost:9000/v1/audio/transcriptions", body, {
    "Content-Type": "multipart/form-data; boundary=" + boundary, "Authorization": "Bearer " + sys.argv[2]})
try:
    print(urllib.request.urlopen(request, timeout=120).read().decode())
except urllib.error.HTTPError as error:
    print(error.read().decode())
"""


@pytest.fixture(scope="module")
def offline(stack):
    """A second container of the service without any network, on the model cache of the stack."""
    container = stack.inspect()
    volume = next(mount["Name"] for mount in container["Mounts"] if mount["Destination"] == "/cache")
    name = f"{stack.project}-offline"
    api_key = secrets.token_hex(16)

    def request(audio: bytes, response_format: str) -> dict:
        command = ["docker", "exec", "-i", name, "python3", "-c", REQUEST_INSIDE, response_format, api_key]
        return json.loads(run(command, input=audio, timeout=180).stdout)

    try:
        run(
            [
                "docker", "run", "-d", "--name", name, "--network", "none", "--init", "--user", "10001:10001",
                "--read-only", "--tmpfs", "/tmp:size=256m,mode=1777", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges:true", "--memory", str(MEMORY_LIMIT), *GPU_OPTIONS,
                "-v", f"{volume}:/cache",
                "-e", "XDG_CACHE_HOME=/cache", "-e", f"API_KEY={api_key}", "-e", "ASR_LANGUAGES=en,pt",
                container["Config"]["Image"],
            ]
        )  # fmt: skip
        check = "import urllib.request; urllib.request.urlopen('http://localhost:9000/health', timeout=4)"
        deadline = time.monotonic() + 90
        while run(["docker", "exec", name, "python3", "-c", check], check=False).returncode:
            if time.monotonic() > deadline:
                logs = run(["docker", "logs", "--tail", "50", name], check=False)
                pytest.fail(f"not healthy without a network:\n{(logs.stdout + logs.stderr).decode()}", pytrace=False)
            time.sleep(1)
        yield request
    finally:
        run(["docker", "rm", "-f", "-v", name], check=False, start_new_session=True)


@pytest.mark.slow
def test_transcribes_without_network(offline, jfk):
    assert "country" in offline(jfk, "json").get("text", "")


@pytest.mark.slow
def test_diarizes_without_network(offline, sample):
    body = offline(sample("1-two-speakers-en.wav").read_bytes(), "diarized_json")
    assert {segment["speaker"] for segment in body.get("segments", [])} == {"A", "B"}, body
