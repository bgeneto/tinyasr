import json
import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from threading import BoundedSemaphore, Event, Thread

from tinyasr_diarize.config import Config
from tinyasr_diarize.merge import Turn

logger = logging.getLogger(__name__)

# How soon a cancellation is noticed
POLL_SECONDS = 0.2


class DiarizationError(RuntimeError):
    pass


class DiarizationTimeout(DiarizationError):
    pass


class DiarizationCancelled(Exception):
    """The caller no longer wants the result; this is not a failure."""


class Diarizer:
    """
    Diarizes in worker processes, for at most `concurrency` requests at once; further requests wait. Only sherpa-onnx
    can be told the number of speakers, so it does every run that needs one.
    """

    def __init__(self, config: Config, command: list[str] | None = None):
        self.timeout = config.timeout
        self._engine = config.engine
        self._device = config.device
        self._slots = BoundedSemaphore(config.concurrency)
        self._command = [
            *(command or [sys.executable, "-m", "tinyasr_diarize.worker"]),
            f"--threshold={config.threshold}",
            f"--threads={config.threads}",
        ]

    def diarize(
        self, audio, min_speakers: int | None = None, max_speakers: int | None = None, cancel: Event | None = None
    ) -> list[Turn]:
        """
        Returns the speaker turns of a float32 16 kHz waveform (a NumPy array or other buffer). Setting `cancel` stops
        it, whether it is waiting or running, with DiarizationCancelled.
        """
        view = memoryview(audio)
        if view.format != "f":
            raise TypeError("The audio must be float32")
        if not view.nbytes:
            return []
        data = view.cast("B")
        cancel = cancel or Event()
        while not self._slots.acquire(timeout=POLL_SECONDS):
            _check(cancel)
        try:
            # One time limit for the request, even if it needs a second run
            deadline = time.monotonic() + self.timeout
            if min_speakers and min_speakers == max_speakers:
                return self._run(data, deadline, cancel, min_speakers)
            turns = self._run(data, deadline, cancel)
            count = len({speaker for _, _, speaker in turns})
            if count and min_speakers and count < min_speakers:
                return self._run(data, deadline, cancel, min_speakers)
            if max_speakers and count > max_speakers:
                return self._run(data, deadline, cancel, max_speakers)
            return turns
        finally:
            self._slots.release()

    def _run(self, data: memoryview, deadline: float, cancel: Event, num_clusters: int = -1) -> list[Turn]:
        engine = self._engine if num_clusters < 0 else "sherpa"
        try:
            return self._process(data, deadline, cancel, engine, self._device, num_clusters)
        except DiarizationTimeout:
            raise
        except DiarizationError:
            if (engine, self._device) != ("nemotron", "cuda"):
                raise
            # Typically the GPU is out of memory
            logger.warning("Diarization on the GPU failed; repeating it on the CPU")
            return self._process(data, deadline, cancel, engine, "cpu", num_clusters)

    def _process(
        self, data: memoryview, deadline: float, cancel: Event, engine: str, device: str, num_clusters: int
    ) -> list[Turn]:
        _check(cancel)
        try:
            with subprocess.Popen(
                [*self._command, f"--engine={engine}", f"--device={device}", f"--num-clusters={num_clusters}"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                # NumPy only holds the audio there, but would start a thread per core
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            ) as process:
                # A thread sends the audio: Python 3.12's communicate() stops sending its input after a timeout
                stdin, process.stdin = process.stdin, None
                sender = Thread(target=_send, args=(stdin, data))
                try:
                    sender.start()
                    stdout, stderr = _wait(process, deadline, cancel)
                finally:
                    process.kill()  # does nothing if the process has already been waited for
                    if sender.is_alive():
                        sender.join()
        except subprocess.TimeoutExpired as e:
            logger.error("Diarization took longer than %gs and was stopped", self.timeout)
            raise DiarizationTimeout("Speaker diarization timed out") from e
        except OSError as e:
            logger.error("Could not start the diarization process: %s", e)
            raise DiarizationError("Speaker diarization failed") from e
        if process.returncode:
            reason = f"exit status {process.returncode}"
            if process.returncode < 0:
                reason = f"killed by {signal.Signals(-process.returncode).name}"
                if process.returncode == -signal.SIGKILL:
                    reason += ", probably out of memory"
            logger.error("The diarization process failed (%s): %s", reason, _tail(stderr))
            raise DiarizationError("Speaker diarization failed")
        try:
            # Only the last line: native libraries may print before it
            turns = json.loads(stdout.strip().splitlines()[-1])
            return [(float(start), float(end), int(speaker)) for start, end, speaker in turns]
        except (IndexError, TypeError, ValueError) as e:
            logger.error("Unreadable output of the diarization process (%s): %s", e, _tail(stderr))
            raise DiarizationError("Speaker diarization failed") from e


def _check(cancel: Event):
    if cancel.is_set():
        logger.info("Diarization cancelled")
        raise DiarizationCancelled


def _send(pipe, data: memoryview):
    # The process may end, or be killed, without reading everything
    with suppress(BrokenPipeError), pipe:
        pipe.write(data)


def _wait(process: subprocess.Popen, deadline: float, cancel: Event) -> tuple[bytes, bytes]:
    """Returns the output of the process, unless the time runs out or it is cancelled first."""
    while True:
        _check(cancel)
        remaining = deadline - time.monotonic()
        try:
            return process.communicate(timeout=max(min(remaining, POLL_SECONDS), 0))
        except subprocess.TimeoutExpired:
            if remaining <= POLL_SECONDS:
                raise


def _tail(output: bytes) -> str:
    return output.decode(errors="replace").strip()[-2000:] or "no diagnostics"
