"""The engine with a fake worker: what it passes on, and how it copes with a worker that misbehaves."""

import json
import os
import sys
import textwrap
import time
from array import array
from concurrent.futures import ThreadPoolExecutor

import pytest
from tinyasr_diarize.config import Config
from tinyasr_diarize.engine import DiarizationError, DiarizationTimeout, Diarizer

AUDIO = array("f", [0.25] * 16000)

# Logs what it was given, then behaves as told. "counts" maps --num-clusters to the number of speakers to report.
FAKE_WORKER = """
import json, os, signal, sys, time
plan = json.loads(sys.argv[1])
args = dict(arg.lstrip("-").split("=") for arg in sys.argv[2:])
start = time.monotonic()
data = sys.stdin.buffer.read()
clusters = int(args["num-clusters"])
time.sleep(plan.get("sleep", 0))
with open(plan["log"], "a") as log:
    entry = {"args": args, "bytes": len(data), "pid": os.getpid(), "start": start, "end": time.monotonic()}
    log.write(json.dumps(entry) + "\\n")
if plan.get("mode") == "crash":
    sys.exit("boom")
if plan.get("mode") == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
if "output" in plan:
    print(plan["output"])
    sys.exit()
speakers = plan.get("counts", {}).get(str(clusters), max(clusters, 0))
print("a library may print first")
print(json.dumps([[i, i + 0.5, i] for i in range(speakers)]))
"""


@pytest.fixture
def make(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(FAKE_WORKER))
    log = tmp_path / "log"

    def create(timeout=20, concurrency=1, **plan):
        config = Config(threads=3, threshold=0.7, concurrency=concurrency, timeout=timeout)
        return Diarizer(config, [sys.executable, str(script), json.dumps(plan | {"log": str(log)})])

    create.runs = lambda: [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return create


def clusters(make):
    return [int(run["args"]["num-clusters"]) for run in make.runs()]


def test_passes_audio_and_settings_and_returns_turns(make):
    assert make(counts={"-1": 2}).diarize(AUDIO) == [(0.0, 0.5, 0), (1.0, 1.5, 1)]
    [run] = make.runs()
    assert run["bytes"] == len(AUDIO) * 4
    assert run["args"] == {"threshold": "0.7", "threads": "3", "num-clusters": "-1"}


def test_equal_min_and_max_is_an_exact_count(make):
    assert len(make().diarize(AUDIO, 3, 3)) == 3
    assert clusters(make) == [3]


@pytest.mark.parametrize(
    "found, low, high, expected",
    [
        (3, None, None, [-1]),
        (3, 2, 4, [-1]),
        (3, 3, None, [-1]),
        (3, None, 3, [-1]),
        (1, 2, 4, [-1, 2]),
        (6, 2, 4, [-1, 4]),
        (1, 3, None, [-1, 3]),
        (6, None, 1, [-1, 1]),
    ],
)
def test_runs_again_only_if_the_count_is_out_of_range(make, found, low, high, expected):
    turns = make(counts={"-1": found}).diarize(AUDIO, low, high)
    assert clusters(make) == expected
    assert len(turns) == (found if len(expected) == 1 else expected[-1])


def test_no_turns_are_not_retried(make):
    assert make(counts={"-1": 0}).diarize(AUDIO, 2, 4) == []
    assert clusters(make) == [-1]


def test_empty_audio_needs_no_worker(make):
    assert make().diarize(array("f")) == []
    assert make.runs() == []


def test_audio_must_be_float32(make):
    with pytest.raises(TypeError):
        make().diarize(array("h", [1, 2]))


def test_timeout_kills_and_reaps_the_worker(make, tmp_path):
    pid_file = tmp_path / "pid"
    script = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    diarizer = Diarizer(Config(timeout=1), [sys.executable, "-c", script])
    start = time.monotonic()
    with pytest.raises(DiarizationTimeout):
        diarizer.diarize(AUDIO)
    assert time.monotonic() - start < 10
    with pytest.raises(ProcessLookupError):  # a zombie would still accept the signal
        os.kill(int(pid_file.read_text()), 0)


def test_both_runs_share_the_time_limit(make):
    with pytest.raises(DiarizationTimeout):
        make(timeout=1.5, sleep=1, counts={"-1": 1}).diarize(AUDIO, 2, None)


@pytest.mark.parametrize("mode, reason", [("crash", "exit status 1"), ("kill", "probably out of memory")])
def test_dead_worker(make, caplog, mode, reason):
    with pytest.raises(DiarizationError) as error:
        make(mode=mode).diarize(AUDIO)
    assert not isinstance(error.value, DiarizationTimeout)
    assert reason in caplog.text


@pytest.mark.parametrize("output", ["", "not json", "{}x", "5", "[[1, 2]]", '[["a", 1, 0]]', "[1]"])
def test_bad_output(make, caplog, output):
    with pytest.raises(DiarizationError):
        make(output=output).diarize(AUDIO)
    assert "Unreadable output" in caplog.text


def test_worker_that_cannot_start():
    with pytest.raises(DiarizationError):
        Diarizer(Config(), ["/no/such/program"]).diarize(AUDIO)


@pytest.mark.parametrize("concurrency, at_most", [(1, 1), (2, 2)])
def test_concurrency_is_limited_and_others_wait(make, concurrency, at_most):
    diarizer = make(concurrency=concurrency, sleep=0.5)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: diarizer.diarize(AUDIO), range(4))) == [[]] * 4
    runs = make.runs()
    assert len(runs) == 4
    running = [sum(other["start"] <= run["start"] < other["end"] for other in runs) for run in runs]
    assert max(running) <= at_most


def test_slot_is_freed_after_a_failure(make):
    diarizer = make(mode="crash")
    for _ in range(3):
        with pytest.raises(DiarizationError):
            diarizer.diarize(AUDIO)
