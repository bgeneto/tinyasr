import json
import logging
import os
import signal
import subprocess
import sys
import time
from threading import BoundedSemaphore

from tinyasr_diarize.config import Config
from tinyasr_diarize.merge import Turn

logger = logging.getLogger(__name__)


class DiarizationError(RuntimeError):
    pass


class DiarizationTimeout(DiarizationError):
    pass


class Diarizer:
    """Runs one worker process per diarization, at most `concurrency` at once; further requests wait."""

    def __init__(self, config: Config, command: list[str] | None = None):
        self.timeout = config.timeout
        self._slots = BoundedSemaphore(config.concurrency)
        self._command = [
            *(command or [sys.executable, "-m", "tinyasr_diarize.worker"]),
            f"--threshold={config.threshold}",
            f"--threads={config.threads}",
        ]

    def diarize(self, audio, min_speakers: int | None = None, max_speakers: int | None = None) -> list[Turn]:
        """Returns the speaker turns of a float32 16 kHz waveform (a NumPy array or other buffer)."""
        view = memoryview(audio)
        if view.format != "f":
            raise TypeError("The audio must be float32")
        if not view.nbytes:
            return []
        data = view.cast("B")
        with self._slots:
            # One time limit for the request, even if it needs a second run
            deadline = time.monotonic() + self.timeout
            if min_speakers and min_speakers == max_speakers:
                return self._run(data, deadline, min_speakers)
            turns = self._run(data, deadline)
            count = len({speaker for _, _, speaker in turns})
            if count and min_speakers and count < min_speakers:
                return self._run(data, deadline, min_speakers)
            if max_speakers and count > max_speakers:
                return self._run(data, deadline, max_speakers)
            return turns

    def _run(self, data: memoryview, deadline: float, num_clusters: int = -1) -> list[Turn]:
        try:
            # run() kills and reaps the process when the time is up
            process = subprocess.run(
                [*self._command, f"--num-clusters={num_clusters}"],
                input=data,
                capture_output=True,
                # NumPy only holds the audio there, but would start a thread per core
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
                timeout=max(deadline - time.monotonic(), 0),
            )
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
            logger.error("The diarization process failed (%s): %s", reason, _tail(process.stderr))
            raise DiarizationError("Speaker diarization failed")
        try:
            # Only the last line: native libraries may print before it
            turns = json.loads(process.stdout.strip().splitlines()[-1])
            return [(float(start), float(end), int(speaker)) for start, end, speaker in turns]
        except (IndexError, TypeError, ValueError) as e:
            logger.error("Unreadable output of the diarization process (%s): %s", e, _tail(process.stderr))
            raise DiarizationError("Speaker diarization failed") from e


def _tail(output: bytes) -> str:
    return output.decode(errors="replace").strip()[-2000:] or "no diagnostics"
