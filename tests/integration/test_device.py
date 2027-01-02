"""DEVICE and GPU_ID. The tests that need a GPU run with TEST_DEVICE=gpu."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from harness import DEVICE, GPU_ID, IMAGE, PROJECT_PREFIX, compose_command, ok, repeated_wav, run, transcribe

needs_gpu = pytest.mark.skipif(DEVICE != "gpu", reason="needs TEST_DEVICE=gpu")
UUID = "GPU-00000000-0000-0000-0000-000000000000"


def compose_config(tmp_path, **settings):
    env_file = tmp_path / "env"
    env_file.write_text("".join(f"{key}={value}\n" for key, value in {"API_KEY": "x", **settings}.items()))
    return run(compose_command(PROJECT_PREFIX + "config", env_file, "config", "--format", "json"), check=False)


@pytest.mark.parametrize(
    "settings, device, gpus",
    [
        ({}, "cpu", None),
        ({"DEVICE": "", "GPU_ID": "1"}, "cpu", None),
        ({"DEVICE": "cpu", "GPU_ID": "1"}, "cpu", None),
        ({"DEVICE": "gpu"}, "gpu", ["0"]),
        ({"DEVICE": "gpu", "GPU_ID": "2"}, "gpu", ["2"]),
        ({"DEVICE": "gpu", "GPU_ID": UUID}, "gpu", [UUID]),
        ({"DEVICE": "cuda", "GPU_ID": "2"}, "cuda", ["2"]),  # the earlier name
    ],
)
def test_device_selects_image_and_gpu(tmp_path, settings, device, gpus):
    result = compose_config(tmp_path, **settings)
    assert result.returncode == 0, result.stderr.decode()
    service = json.loads(result.stdout)["services"]["tinyasr"]
    assert service["image"].endswith(f"-{device}") and service["build"]["target"] == device
    assert service["environment"]["DEVICE"] == device
    devices = service.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices")
    assert (devices and devices[0]["device_ids"]) == gpus
    assert service["read_only"] is True and service["cap_drop"] == ["ALL"]


@pytest.mark.parametrize(
    "settings, gigabytes",
    [
        ({}, 4),
        ({"DEVICE": "gpu"}, 6),
        ({"DEVICE": "gpu", "MEMORY_LIMIT": ""}, 6),
        ({"DEVICE": "cuda"}, 6),
        ({"MEMORY_LIMIT": "3g"}, 3),
        ({"DEVICE": "gpu", "MEMORY_LIMIT": "8g"}, 8),
    ],
)
def test_memory_limit_depends_on_the_device(tmp_path, settings, gigabytes):
    result = compose_config(tmp_path, **settings)
    assert result.returncode == 0, result.stderr.decode()
    service = json.loads(result.stdout)["services"]["tinyasr"]
    assert int(service["mem_limit"]) == int(service["memswap_limit"]) == gigabytes * 1024**3


def test_unknown_device_is_refused(tmp_path):
    result = compose_config(tmp_path, DEVICE="nvidia")
    assert result.returncode and "nvidia.yaml" in result.stderr.decode()


def gpu_memory(stack) -> int:
    """MiB in use on the GPU, by anything: nothing else should start or stop using it during a test."""
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(run(["docker", "exec", stack.container_id(), *command]).stdout)


@needs_gpu
def test_refuses_to_start_without_a_gpu():
    result = run(["docker", "run", "--rm", "--network", "none", "-e", "API_KEY=x", IMAGE], check=False)
    error = result.stderr.decode()
    assert result.returncode == 1 and "Traceback" not in error, error
    assert re.search(r"^Error: .*DEVICE", error, re.MULTILINE), error


@needs_gpu
def test_unknown_gpu_is_refused(start_stack):
    with pytest.raises(RuntimeError, match="unknown device|no such device|did not start"):
        start_stack(GPU_ID="99")


@pytest.fixture(scope="module")
def speech(sample) -> bytes:
    return repeated_wav([sample("1-two-speakers-en.wav"), sample("2-two-speakers-en.wav")], 600)


@needs_gpu
def test_transcribes_on_the_gpu(stack, speech):
    """Ten minutes take the CPU about seven seconds."""
    with stack.client() as client:
        ok(transcribe(client, speech, language="en"))
        start = time.monotonic()
        text = ok(transcribe(client, speech, language="en")).json()["text"]
        elapsed = time.monotonic() - start
    assert len(text.split()) > 1000
    assert elapsed < 4, f"took {elapsed:.1f}s"
    # From within the container, only the chosen GPU is visible
    gpus = run(["docker", "exec", stack.container_id(), "nvidia-smi", "-L"]).stdout.decode()
    assert gpus.count("GPU ") == 1, gpus


@needs_gpu
def test_same_text_for_requests_at_the_same_time(stack, speech):
    def post(_) -> str:
        with stack.client() as client:
            return ok(transcribe(client, speech, language="en")).json()["text"]

    with ThreadPoolExecutor(4) as pool:
        assert len(set(pool.map(post, range(4)))) == 1


@needs_gpu
def test_keywords_and_prompt_still_work(stack, jfk):
    """They are not supported by the GPU decoder, so the CPU serves these requests."""
    with stack.client() as client:
        for data in ({"prompt": "John F. Kennedy"}, {"keywords[]": ["Kennedy"]}):
            assert "country" in ok(transcribe(client, jfk, "jfk.flac", language="en", **data)).json()["text"]


def wait_for_memory(stack, below: float) -> int:
    deadline = time.monotonic() + 45
    while (used := gpu_memory(stack)) > below:
        assert time.monotonic() < deadline, f"still {used} MiB in use, expected less than {below:.0f}"
        time.sleep(1)
    return used


@needs_gpu
@pytest.mark.slow
def test_idle_gpu_memory_is_freed(start_stack, speech, jfk):
    """GPU_IDLE_TIMEOUT frees the working memory, and MODEL_IDLE_TIMEOUT, a little later, the model too."""
    stack = start_stack(ASR_LANGUAGES="en", GPU_IDLE_TIMEOUT="3", MODEL_IDLE_TIMEOUT="20")
    try:
        with stack.client() as client:
            text = ok(transcribe(client, speech, language="en")).json()["text"]
            busy = gpu_memory(stack)
            idle = wait_for_memory(stack, busy - 1000)
            start = time.monotonic()
            ok(transcribe(client, jfk, "jfk.flac", language="en"))
            assert time.monotonic() - start < 1.5
            assert ok(transcribe(client, speech, language="en")).json()["text"] == text
            unloaded = wait_for_memory(stack, idle - 100)
            assert ok(transcribe(client, speech, language="en")).json()["text"] == text
        print(f"GPU memory in MiB: busy {busy}, idle {idle}, model unloaded {unloaded}")
        logs = stack.logs()
        assert "Freed the GPU's working memory" in logs and "Unloaded the model" in logs
        assert "Traceback" not in logs and " ERROR " not in logs, logs[-4000:]
    finally:
        stack.down()
