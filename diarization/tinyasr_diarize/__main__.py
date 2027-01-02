import ctypes
import logging
import sys

from tinyasr_diarize.config import load


def check_gpu():
    """Exits unless CUDA finds a GPU, rather than failing later, when the models are loaded."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        usable = not cuda.cuInit(0) and not cuda.cuDeviceGetCount(ctypes.byref(count)) and count.value > 0
    except OSError:
        usable = False
    if not usable:
        sys.exit(
            "Error: DEVICE=cuda, but no NVIDIA GPU is usable: check the driver, the NVIDIA Container Toolkit and GPU_ID"
            " (see nvidia-smi -L), or set DEVICE=cpu"
        )


try:
    config = load()
except ValueError as e:
    sys.exit(f"Error: {e}")
if config.device == "cuda":
    check_gpu()
if config.asr_pt_model == "pt-br":
    from tinyasr_diarize import ptbr  # noqa: E402

    try:
        ptbr.install(config.device)
    except FileNotFoundError as e:
        sys.exit(f"Error: {e}")

# Only now: importing upstream reads its settings and lists its models
from app import service, webservice  # noqa: E402

from tinyasr_diarize import api  # noqa: E402

logging.getLogger("tinyasr_diarize").info("Device: %s", config.device)
if config.device == "cuda":
    from tinyasr_diarize import gpu  # noqa: E402

    gpu.install(service.asr_model, config)
api.install(webservice.app, config)
webservice.start()
