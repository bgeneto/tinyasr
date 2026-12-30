"""Public sample recordings, downloaded once into tests/.cache."""

import hashlib
import os
import urllib.request
from pathlib import Path

import pytest

CACHE = Path(__file__).resolve().parent / ".cache" / "samples"

_UPSTREAM = "https://raw.githubusercontent.com/ahmetoner/tinyasr-service/0.1.0/tests/data/"
_SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"

SAMPLES = {
    "jfk.flac": (_UPSTREAM, "1ea6f857b2b7f616f05834b271a1d6ebf6055e51827c2f03e55c761ec60904b3"),
    "1-two-speakers-en.wav": (_SHERPA, "f1c877dc01595e28be7147bf2fe38e5268147a868bf3fdb5c37b97f5940e21f3"),
    "2-two-speakers-en.wav": (_SHERPA, "ee9c33d34e8f0fda4b78277f609944a1565aa16e6e2146f4cb8f0efb0d70030b"),
    "0-four-speakers-zh.wav": (_SHERPA, "bedf036caed208386c67b4ef4b11f83d74dd0d420b102163a1c33cd09cde7010"),
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_sample(name: str) -> Path:
    base_url, checksum = SAMPLES[name]
    path = CACHE / name
    if path.is_file() and _sha256(path.read_bytes()) == checksum:
        return path
    try:
        with urllib.request.urlopen(base_url + name, timeout=60) as response:
            data = response.read()
    except OSError as error:
        pytest.skip(f"cannot download the sample {name} ({error}); once fetched it stays in tests/.cache")
    if _sha256(data) != checksum:
        pytest.fail(f"the download of {name} does not have the expected SHA-256 checksum", pytrace=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{name}.{os.getpid()}.part")
    partial.write_bytes(data)
    partial.replace(path)
    return path


@pytest.fixture(scope="session")
def sample():
    """sample(name) returns the path of a public sample."""
    return fetch_sample
