"""The engine with a fake worker: what it passes on, and how it copes with a worker that misbehaves."""

import json
import os
import sys
import textwrap
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Timer

import pytest
from tinyasr_diarize.config import Config
from tinyasr_diarize.engine import DiarizationCancelled, DiarizationError, DiarizationTimeout, Diarizer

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
if plan.get("mode") == "crash" or f"{args['engine']} {args['device']}" in plan.get("broken", []):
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

    def create(timeout=20, concurrency=1, engine="nemotron", device="cpu", **plan):
        config = Config(
            engine=engine, device=device, threads=3, threshold=0.7, concurrency=concurrency, timeout=timeout
        )
        return Diarizer(config, [sys.executable, str(script), json.dumps(plan | {"log": str(log)})])

    create.runs = lambda: [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return create


def clusters(make):
    return [int(run["args"]["num-clusters"]) for run in make.runs()]


def used(make):
    return [(run["args"]["engine"], run["args"]["device"]) for run in make.runs()]


def test_passes_audio_and_settings_and_returns_turns(make):
    assert make(counts={"-1": 2}).diarize(AUDIO) == [(0.0, 0.5, 0), (1.0, 1.5, 1)]
    [run] = make.runs()
    assert run["bytes"] == len(AUDIO) * 4
    assert run["args"] == {
        "threshold": "0.7",
        "threads": "3",
        "engine": "nemotron",
        "device": "cpu",
        "num-clusters": "-1",
    }


@pytest.mark.parametrize("engine", ["nemotron", "sherpa"])
def test_equal_min_and_max_is_an_exact_count_from_sherpa(make, engine):
    assert len(make(engine=engine, device="cuda").diarize(AUDIO, 3, 3)) == 3
    assert clusters(make) == [3]
    assert used(make) == [("sherpa", "cuda")]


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
@pytest.mark.parametrize("engine, device", [("nemotron", "cpu"), ("nemotron", "cuda"), ("sherpa", "cpu")])
def test_runs_again_only_if_the_count_is_out_of_range(make, engine, device, found, low, high, expected):
    turns = make(engine=engine, device=device, counts={"-1": found}).diarize(AUDIO, low, high)
    assert clusters(make) == expected
    # Only sherpa-onnx can be told a number of speakers
    assert used(make) == [(engine, device), ("sherpa", device)][: len(expected)]
    assert len(turns) == (found if len(expected) == 1 else expected[-1])


def test_no_turns_are_not_retried(make):
    assert make(counts={"-1": 0}).diarize(AUDIO, 2, 4) == []
    assert clusters(make) == [-1]


def test_a_failed_gpu_run_is_repeated_on_the_cpu(make, caplog):
    assert len(make(device="cuda", broken=["nemotron cuda"], counts={"-1": 2}).diarize(AUDIO)) == 2
    assert used(make) == [("nemotron", "cuda"), ("nemotron", "cpu")]
    assert ("WARNING", "Diarization on the GPU failed; repeating it on the CPU") in [
        (record.levelname, record.getMessage()) for record in caplog.records
    ]


def test_the_cpu_repeat_can_be_followed_by_a_forced_run(make):
    assert len(make(device="cuda", broken=["nemotron cuda"], counts={"-1": 1}).diarize(AUDIO, 2, 4)) == 2
    assert used(make) == [("nemotron", "cuda"), ("nemotron", "cpu"), ("sherpa", "cuda")]


def test_the_cpu_repeat_happens_only_once(make):
    with pytest.raises(DiarizationError):
        make(device="cuda", mode="crash").diarize(AUDIO)
    assert used(make) == [("nemotron", "cuda"), ("nemotron", "cpu")]


@pytest.mark.parametrize("engine, device", [("nemotron", "cpu"), ("sherpa", "cpu"), ("sherpa", "cuda")])
def test_other_failures_are_not_repeated(make, engine, device):
    with pytest.raises(DiarizationError):
        make(engine=engine, device=device, mode="crash").diarize(AUDIO)
    assert used(make) == [(engine, device)]


def test_no_cpu_repeat_after_a_timeout(make, caplog):
    with pytest.raises(DiarizationTimeout):
        make(device="cuda", timeout=1, sleep=30).diarize(AUDIO)
    assert "repeating" not in caplog.text


def test_no_cpu_repeat_after_a_cancellation(make, caplog):
    with pytest.raises(DiarizationCancelled):
        make(device="cuda", sleep=30).diarize(AUDIO, cancel=cancel_after(1))
    assert "repeating" not in caplog.text


def test_the_cpu_repeat_shares_the_time_limit(make):
    with pytest.raises(DiarizationTimeout):
        make(device="cuda", timeout=1.5, sleep=1, broken=["nemotron cuda"]).diarize(AUDIO)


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


def cancel_after(seconds: float) -> Event:
    cancel = Event()
    Timer(seconds, cancel.set).start()
    return cancel


# Hangs, without reading the audio, unless it is asked for a number of speakers
STUCK_WORKER = """
import os, sys, time
if sys.argv[-1] == "--num-clusters=-1":
    open(sys.argv[1], "w").write(str(os.getpid()))
    time.sleep(60)
sys.stdin.buffer.read()
print("[]")
"""

# More than fits into a pipe, and than it takes a moment to send
LONG_AUDIO = array("f", [0.25]) * (4 * 1024 * 1024)


def test_cancel_while_running_kills_the_worker_and_frees_the_slot(tmp_path, caplog):
    pid_file = tmp_path / "pid"
    diarizer = Diarizer(Config(concurrency=1), [sys.executable, "-c", STUCK_WORKER, str(pid_file)])
    start = time.monotonic()
    with caplog.at_level("INFO", logger="tinyasr_diarize"), pytest.raises(DiarizationCancelled):
        diarizer.diarize(LONG_AUDIO, cancel=cancel_after(1))
    assert time.monotonic() - start < 3
    with pytest.raises(ProcessLookupError):  # a zombie would still accept the signal
        os.kill(int(pid_file.read_text()), 0)
    assert [(record.levelname, record.exc_info) for record in caplog.records] == [("INFO", None)]
    assert diarizer.diarize(AUDIO, 2, 2, cancel=cancel_after(10)) == []


def test_cancel_while_waiting_for_a_slot(make):
    diarizer = make(concurrency=1, sleep=3)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(diarizer.diarize, AUDIO)
        time.sleep(0.5)
        start = time.monotonic()
        with pytest.raises(DiarizationCancelled):
            diarizer.diarize(AUDIO, cancel=cancel_after(0.3))
        assert time.monotonic() - start < 2 and not first.done()
        assert first.result() == []
    assert len(make.runs()) == 1


def test_a_cancelled_request_starts_no_worker(make):
    cancel = Event()
    cancel.set()
    with pytest.raises(DiarizationCancelled):
        make().diarize(AUDIO, cancel=cancel)
    assert make.runs() == []


def test_large_audio_reaches_a_worker_that_is_slow_to_read():
    script = "import sys, time; time.sleep(1); print([[0, len(sys.stdin.buffer.read()), 0]])"
    diarizer = Diarizer(Config(timeout=20), [sys.executable, "-c", script])
    assert diarizer.diarize(LONG_AUDIO) == [(0.0, len(LONG_AUDIO) * 4, 0)]


def test_worker_that_never_reads_times_out():
    diarizer = Diarizer(Config(timeout=1), [sys.executable, "-c", "import time; time.sleep(60)"])
    start = time.monotonic()
    with pytest.raises(DiarizationTimeout):
        diarizer.diarize(LONG_AUDIO)
    assert time.monotonic() - start < 10


def test_worker_that_exits_without_reading(caplog):
    with pytest.raises(DiarizationError):
        Diarizer(Config(), [sys.executable, "-c", "raise SystemExit('boom')"]).diarize(LONG_AUDIO)
    assert "exit status 1" in caplog.text
