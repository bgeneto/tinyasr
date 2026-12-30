import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    enabled: bool = True
    threads: int = 4
    threshold: float = 0.85
    concurrency: int = 1
    timeout: float = 1800


def _flag(value: str) -> bool:
    return {"true": True, "false": False}[value.lower()]


def load(environ: Mapping[str, str] = os.environ) -> Config:
    """Reads the DIARIZATION_* variables; unset or empty means the default, anything invalid raises ValueError."""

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
        enabled=read("DIARIZATION_ENABLED", _flag, lambda _: True, "true or false"),
        threads=read("DIARIZATION_THREADS", int, lambda n: 1 <= n <= 256, "an integer from 1 to 256"),
        threshold=read("DIARIZATION_THRESHOLD", float, lambda x: 0 < x <= 1, "a number above 0 and at most 1"),
        concurrency=read("DIARIZATION_CONCURRENCY", int, lambda n: 1 <= n <= 64, "an integer from 1 to 64"),
        timeout=read("DIARIZATION_TIMEOUT", float, lambda x: 1 <= x <= 86400, "seconds from 1 to 86400"),
    )
