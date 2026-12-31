"""The worker without NumPy or any model: what it says to the NeMo library, and what it prints."""

import ctypes
import os
import subprocess
import sys
from array import array
from pathlib import Path

import pytest
from tinyasr_diarize import worker

PACKAGE_ROOT = Path(worker.__file__).parents[1]
DATA = array("f", [0.25] * 16000).tobytes()


class FakeNemo:
    """Stands in for the loaded library. `failing` names a function that reports an error."""

    def __init__(self, segments=(), failing=None):
        self.segments, self.failing, self.calls = segments, failing, []

    def __getattr__(self, name):
        def function(*args):
            short = name.removeprefix("nemo_speech_diar_")
            self.calls.append((short, args))
            if short == self.failing:
                return 2
            if short == "segments":
                _, _, out, capacity, count = args
                for index, segment in enumerate(self.segments[:capacity]):
                    out[index] = worker.Segment(*segment)
                count._obj.value = len(self.segments)
            return 0

        return function

    def nemo_speech_asr_last_error(self):
        return b"out of memory"


@pytest.mark.parametrize("device, gpu", [("cpu", -1), ("cuda", 0)])
def test_nemotron_configures_the_model_and_streams_the_audio(device, gpu):
    library = FakeNemo()
    assert worker.nemotron(library, DATA, device) == []
    assert [name for name, _ in library.calls] == [
        "create",
        "stream_open",
        "stream_push_f32",
        "stream_finish",
        "segments",
    ]
    config = library.calls[0][1][0]._obj
    assert config.size == ctypes.sizeof(worker.ModelConfig)
    assert config.model_path == str(worker.MODEL_DIR / "nemotron.gguf").encode()
    assert (config.gpu, config.preset, config.left_context_frames) == (gpu, b"v3-offline", -1)
    assert library.calls[2][1][1:] == (DATA, 16000, 16000)


def test_nemotron_returns_sorted_turns_with_speakers_from_zero():
    library = FakeNemo([(2.00049, 3.5, 2), (0.0, 1.23456, 1)])
    assert worker.nemotron(library, DATA, "cpu") == [(0.0, 1.235, 0), (2.0, 3.5, 1)]
    count_only, fill = [args for name, args in library.calls if name == "segments"]
    assert count_only[1:4] == (None, None, 0)
    assert fill[3] == 2


@pytest.mark.parametrize("name", ["create", "stream_open", "stream_push_f32", "stream_finish", "segments"])
def test_a_failing_call_ends_the_process_with_the_message(name):
    library = FakeNemo(failing=name)
    with pytest.raises(SystemExit) as error:
        worker.nemotron(library, DATA, "cpu")
    assert error.value.code == f"nemo_speech_diar_{name} failed: out of memory"
    assert library.calls[-1][0] == name


class Function:
    pass


class Library:
    """Loading it records the environment; it has whatever function is asked for, to receive a prototype."""

    def __init__(self, path):
        self.path = path
        self.environment = os.environ.get("OMP_THREAD_LIMIT"), os.environ.get("CUDA_VISIBLE_DEVICES")

    def __getattr__(self, name):
        setattr(self, name, Function())
        return getattr(self, name)


@pytest.mark.parametrize("device, visible", [("cpu", ""), ("cuda", "0")])
def test_the_environment_is_set_before_the_library_is_loaded(monkeypatch, device, visible):
    monkeypatch.setenv("OMP_THREAD_LIMIT", "99")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(ctypes, "CDLL", Library)
    library = worker.load_nemo(2, device)
    assert (library.path, library.environment) == (worker.NEMO_LIBRARY, ("2", visible))


def test_a_library_that_cannot_be_loaded_ends_the_process_with_the_reason(monkeypatch):
    def fail(path):
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setenv("OMP_THREAD_LIMIT", "99")
    monkeypatch.setattr(ctypes, "CDLL", fail)
    with pytest.raises(SystemExit) as error:
        worker.load_nemo(2, "cuda")
    assert error.value.code == "Could not load the NeMo library: libcuda.so.1: cannot open shared object file"


@pytest.mark.parametrize("engine", ["nemotron", "sherpa"])
@pytest.mark.parametrize(
    "samples",
    [array("f"), array("f", [0.25] * 7999), array("f", [0.0] * 16000), array("f", [-0.0] * 16000)],
    ids=["empty", "short", "silent", "negative zero"],
)
def test_too_short_or_silent_audio_needs_no_model(monkeypatch, engine, samples):
    monkeypatch.setattr(worker, "load_nemo", lambda *_: pytest.fail("loaded"))
    monkeypatch.setattr(worker, "sherpa", lambda *_: pytest.fail("loaded"))
    assert worker.diarize(samples.tobytes(), engine, "cpu", -1, 0.85, 4) == []


def run_main(*args: str, patch: str = "", data: bytes = bytes(64000)) -> subprocess.CompletedProcess:
    code = f"import atexit, os\nfrom tinyasr_diarize import worker\n{patch}\nworker.main()"
    return subprocess.run(
        [sys.executable, "-c", code, *args], input=data, capture_output=True, cwd=PACKAGE_ROOT, timeout=30
    )


ARGS = ("--engine=nemotron", "--device=cpu", "--threshold=0.85", "--threads=4", "--num-clusters=-1")


def test_main_prints_the_turns_as_json():
    result = run_main(*ARGS)
    assert (result.returncode, result.stdout) == (0, b"[]\n")


def test_only_the_turns_reach_stdout():
    patch = """
def diarize(*args):
    os.write(1, b"native noise")
    atexit.register(os.write, 1, b"noise at exit")
    return [(0.0, 1.0, 0)]
worker.diarize = diarize
"""
    result = run_main(*ARGS, patch=patch)
    assert (result.returncode, result.stdout) == (0, b"[[0.0, 1.0, 0]]\n")
    assert b"native noise" in result.stderr and b"noise at exit" in result.stderr


@pytest.mark.parametrize("wrong", ["--engine=other", "--device=gpu"])
def test_main_rejects_unknown_values(wrong):
    result = run_main(*ARGS, wrong)
    assert result.returncode == 2
