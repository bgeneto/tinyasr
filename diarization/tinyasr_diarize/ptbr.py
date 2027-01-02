"""
TinyASR adapted to Brazilian Portuguese, which is built into the image. Only Portuguese uses it: Spanish and Italian
share an upstream model with Portuguese, and stay on that one.
"""

import sys
from pathlib import Path

from tinyasr_kit import models

DIRECTORY = Path("/opt/pt-br")
# Its name among the speech models; upstream gives every name a slot of its own
NAME = "pt-br.tzf"
ONNX_FILES = ("config.json", "tokens.json", "encoder.fp16.onnx", "decoder.fp16.onnx", "joiner.fp16.onnx")


def onnx_directory() -> Path:
    return DIRECTORY / "onnx"


def install(device: str):
    """
    Has Portuguese use the built-in model, or raises FileNotFoundError if a file of it is missing. Must be called before
    upstream's "app" is imported, which lists the models.
    """
    files = [DIRECTORY / NAME]
    if device == "cuda":
        files += [onnx_directory() / file for file in ONNX_FILES]
    if missing := [str(file) for file in files if not file.is_file()]:
        raise FileNotFoundError(
            f"the Brazilian Portuguese model is incomplete, without {', '.join(missing)}: rebuild the image with"
            " docker compose build, or set ASR_PT_MODEL=original"
        )
    models.MODEL_FILES["pt"] = NAME
    fetch_original = models.fetch_model

    def fetch_model(name: str, model_dir: Path) -> Path:
        return DIRECTORY / NAME if name == NAME else fetch_original(name, model_dir)

    # Each module that imported the function by name holds a reference of its own
    for module in ("tinyasr_kit.models", "tinyasr_kit.transcriber", "tinyasr_diarize.gpu"):
        if module in sys.modules:
            sys.modules[module].fetch_model = fetch_model
