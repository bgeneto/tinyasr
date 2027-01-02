"""
The built-in Brazilian Portuguese model, with stand-in files. It needs tinyasr-kit and upstream's "app" package, so it
only runs inside the built image.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("app.config")

from tinyasr_diarize import gpu, ptbr  # noqa: E402
from tinyasr_diarize.config import Config  # noqa: E402
from tinyasr_kit import models, transcriber  # noqa: E402

MODULES = (models, transcriber, gpu)


@pytest.fixture
def directory(monkeypatch, tmp_path):
    """A complete built-in model; what install() changes is restored afterwards."""
    monkeypatch.setattr(ptbr, "DIRECTORY", tmp_path)
    monkeypatch.setattr(models, "MODEL_FILES", dict(models.MODEL_FILES))
    for module in MODULES:
        monkeypatch.setattr(module, "fetch_model", lambda name, model_dir: model_dir / name)
    (tmp_path / "onnx").mkdir()
    for file in (ptbr.NAME, *(f"onnx/{name}" for name in ptbr.ONNX_FILES)):
        (tmp_path / file).touch()
    return tmp_path


def test_only_portuguese_changes_model(directory):
    before = dict(models.MODEL_FILES)
    ptbr.install("cpu")
    assert models.MODEL_FILES == before | {"pt": "pt-br.tzf"}
    assert models.MODEL_FILES["es"] == models.MODEL_FILES["it"] == "en-es-it-pt.tzf"


def test_the_built_in_file_is_used_instead_of_a_download(directory, tmp_path):
    ptbr.install("cpu")
    cache = tmp_path / "cache"
    for module in MODULES:
        assert module.fetch_model("pt-br.tzf", cache) == directory / "pt-br.tzf"
        assert module.fetch_model("en-es-it-pt.tzf", cache) == cache / "en-es-it-pt.tzf"


@pytest.mark.parametrize("device, file", [("cpu", "pt-br.tzf"), ("cuda", "pt-br.tzf"), ("cuda", "onnx/tokens.json")])
def test_a_missing_file_is_refused_and_nothing_changes(directory, device, file):
    (directory / file).unlink()
    before = dict(models.MODEL_FILES)
    with pytest.raises(FileNotFoundError, match=file.rpartition("/")[2]):
        ptbr.install(device)
    assert models.MODEL_FILES == before


def test_the_cpu_does_not_need_the_onnx_files(directory):
    (directory / "onnx" / "encoder.fp16.onnx").unlink()
    ptbr.install("cpu")


def test_the_gpu_runs_it_from_the_built_in_directory(directory, monkeypatch, tmp_path):
    loaded = []
    monkeypatch.setattr(gpu, "fetch", lambda *args: pytest.fail("nothing to download"))
    monkeypatch.setattr(gpu, "_load_model", loaded.append)
    ptbr.install("cuda")
    asr_model = SimpleNamespace(_load=lambda name, language: "on the CPU")
    gpu.install(asr_model, Config(device="cuda"))
    assert isinstance(asr_model._load("pt-br.tzf", "pt"), gpu.GpuTranscriber)
    assert loaded == [directory / "onnx"]
