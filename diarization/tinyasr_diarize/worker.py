"""
Diarizes the audio on stdin (raw float32 mono PCM at 16 kHz) and prints the turns as JSON: [[start, end, speaker]].
It is a process of its own because sherpa-onnx holds the GIL for its whole run, which would freeze the web service,
and because ending it is what gives all its memory back, the GPU's too.
"""

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

MODEL_DIR = Path("/opt/diarization/models")
NEMO_LIBRARY = "/opt/nemo/lib/libnemo_speech_asr_c.so.3"
SAMPLE_RATE = 16000
# Shorter audio cannot hold a turn
MIN_SAMPLES = SAMPLE_RATE // 2

Turns = list[tuple[float, float, int]]


# The structs of nemo_speech/diar.h
class ModelConfig(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("model_path", ctypes.c_char_p),
        ("gpu", ctypes.c_int32),
        ("preset", ctypes.c_char_p),
        ("chunk_frames", ctypes.c_int32),
        ("right_context_frames", ctypes.c_int32),
        ("left_context_frames", ctypes.c_int32),
        ("fifo_frames", ctypes.c_int32),
        ("spkcache_frames", ctypes.c_int32),
        ("update_period_frames", ctypes.c_int32),
    ]


class Segment(ctypes.Structure):
    _fields_ = [("start_time", ctypes.c_double), ("end_time", ctypes.c_double), ("speaker", ctypes.c_int32)]


def load_nemo(threads: int, device: str) -> ctypes.CDLL:
    # The C API has no setting for CPU threads: the library asks OpenMP for 4, whatever the machine has, so
    # OMP_NUM_THREADS changes nothing. OpenMP's limit, which it reads as it is loaded, does make that fewer; nothing
    # makes it more.
    os.environ["OMP_THREAD_LIMIT"] = str(threads)
    if device == "cpu":
        # Keeps the CUDA build away from the GPU, whose state may be the reason for this run
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        library = ctypes.CDLL(NEMO_LIBRARY)
    except OSError as e:
        # The CUDA build needs the NVIDIA driver even to run on the CPU
        sys.exit(f"Could not load the NeMo library: {e}")
    handle, out = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    for name, argtypes in (
        ("create", [ctypes.POINTER(ModelConfig), out]),
        ("stream_open", [handle, out]),
        ("stream_push_f32", [handle, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32]),
        ("stream_finish", [handle]),
        ("segments", [handle, ctypes.c_void_p, ctypes.POINTER(Segment), ctypes.c_size_t,
                      ctypes.POINTER(ctypes.c_size_t)]),
    ):
        function = getattr(library, f"nemo_speech_diar_{name}")
        function.argtypes, function.restype = argtypes, ctypes.c_int
    library.nemo_speech_asr_last_error.argtypes, library.nemo_speech_asr_last_error.restype = [], ctypes.c_char_p
    return library


def nemotron(library, data: bytes, device: str) -> Turns:
    def call(name: str, *args):
        if getattr(library, f"nemo_speech_diar_{name}")(*args):
            message = library.nemo_speech_asr_last_error().decode(errors="replace")
            sys.exit(f"nemo_speech_diar_{name} failed: {message}")

    # Nothing is closed or destroyed: the process ends right after, which frees everything
    model, stream = ctypes.c_void_p(), ctypes.c_void_p()
    config = ModelConfig(
        size=ctypes.sizeof(ModelConfig),
        model_path=os.fsencode(MODEL_DIR / "nemotron.gguf"),
        gpu=0 if device == "cuda" else -1,
        preset=b"v3-offline",
        left_context_frames=-1,  # the preset's; 0 would be a value of its own
    )
    call("create", ctypes.byref(config), ctypes.byref(model))
    # A stream, because one pass over the whole audio is limited in length
    call("stream_open", model, ctypes.byref(stream))
    call("stream_push_f32", stream, data, len(data) // 4, SAMPLE_RATE)
    call("stream_finish", stream)
    # The first call only counts the segments
    count = ctypes.c_size_t()
    call("segments", stream, None, None, 0, ctypes.byref(count))
    segments = (Segment * count.value)()
    if count.value:
        call("segments", stream, None, segments, count.value, ctypes.byref(count))
    turns = [(round(s.start_time, 3), round(s.end_time, 3), s.speaker - 1) for s in segments[: count.value]]
    return sorted(turns, key=lambda turn: turn[0])


def sherpa(data: bytes, num_clusters: int, threshold: float, threads: int) -> Turns:
    import numpy as np
    import sherpa_onnx

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(MODEL_DIR / "segmentation.onnx")
            ),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODEL_DIR / "embedding.onnx"), num_threads=threads
        ),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_clusters, threshold=threshold),
    )
    if not config.validate():
        raise RuntimeError("Invalid diarization configuration; are the model files there?")
    samples = np.frombuffer(data, dtype=np.float32)
    turns = sherpa_onnx.OfflineSpeakerDiarization(config).process(samples).sort_by_start_time()
    return [(round(turn.start, 3), round(turn.end, 3), turn.speaker) for turn in turns]


def diarize(data: bytes, engine: str, device: str, num_clusters: int, threshold: float, threads: int) -> Turns:
    if len(data) // 4 < MIN_SAMPLES or not any(memoryview(data).cast("f")):
        return []
    if engine == "sherpa":
        return sherpa(data, num_clusters, threshold, threads)
    return nemotron(load_nemo(threads, device), data, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("nemotron", "sherpa"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--num-clusters", type=int, default=-1, help="Number of speakers; -1 to use the threshold")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    try:
        # Under memory pressure the kernel should kill this process rather than the web service
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
    # Only the turns may go to stdout: whatever native libraries print, even while exiting, goes to stderr
    stdout = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    turns = diarize(sys.stdin.buffer.read(), args.engine, args.device, args.num_clusters, args.threshold, args.threads)
    print(json.dumps(turns), file=stdout, flush=True)


if __name__ == "__main__":
    main()
