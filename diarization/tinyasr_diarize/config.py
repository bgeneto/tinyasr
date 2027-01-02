import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    device: str = "cpu"
    asr_pt_model: str = "pt-br"
    gpu_batch_size: int = 4
    gpu_idle_timeout: float = 0
    enabled: bool = True
    engine: str = "nemotron"
    threads: int = 4
    threshold: float = 0.85
    concurrency: int = 1
    timeout: float = 1800


def _flag(value: str) -> bool:
    return {"true": True, "false": False}[value.lower()]


def _device(value: str) -> str:
    return "gpu" if value == "cuda" else value  # its name before


def load(environ: Mapping[str, str] = os.environ) -> Config:
    """
    Reads DEVICE, ASR_PT_MODEL and the GPU_* and DIARIZATION_* variables; unset or empty means the default, anything
    invalid raises ValueError.
    """

    def read(name: str, parse: Callable, valid: Callable, expected: str):
        value = environ.get(name, "").strip()
        if not value:
            return getattr(Config, name.removeprefix("DIARIZATION_").lower())
        try:
            parsed = parse(value)
            if valid(parsed):
                return parsed
        except (KeyError, ValueError):
            pass
        raise ValueError(f"Invalid {name} {value!r}: expected {expected}")

    return Config(
        device=read("DEVICE", _device, {"cpu", "gpu"}.__contains__, "cpu or gpu"),
        asr_pt_model=read("ASR_PT_MODEL", str, {"pt-br", "original"}.__contains__, "pt-br or original"),
        gpu_batch_size=read("GPU_BATCH_SIZE", int, lambda n: 1 <= n <= 64, "an integer from 1 to 64"),
        gpu_idle_timeout=read("GPU_IDLE_TIMEOUT", float, lambda x: 0 <= x <= 86400, "seconds from 0 to 86400"),
        enabled=read("DIARIZATION_ENABLED", _flag, lambda _: True, "true or false"),
        engine=read("DIARIZATION_ENGINE", str, {"nemotron", "sherpa"}.__contains__, "nemotron or sherpa"),
        threads=read("DIARIZATION_THREADS", int, lambda n: 1 <= n <= 256, "an integer from 1 to 256"),
        threshold=read("DIARIZATION_THRESHOLD", float, lambda x: 0 < x <= 1, "a number above 0 and at most 1"),
        concurrency=read("DIARIZATION_CONCURRENCY", int, lambda n: 1 <= n <= 64, "an integer from 1 to 64"),
        timeout=read("DIARIZATION_TIMEOUT", float, lambda x: 1 <= x <= 86400, "seconds from 1 to 86400"),
    )
