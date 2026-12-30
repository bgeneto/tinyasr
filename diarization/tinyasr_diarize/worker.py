"""
Diarizes the audio on stdin (raw float32 mono PCM at 16 kHz) and prints the turns as JSON: [[start, end, speaker]].
It is a process of its own because sherpa-onnx holds the GIL for its whole run, which would freeze the web service.
"""

import argparse
import json
import sys
from pathlib import Path

MODEL_DIR = Path("/opt/diarization/models")
SAMPLE_RATE = 16000
# Shorter audio cannot hold a turn
MIN_SAMPLES = SAMPLE_RATE // 2


def diarize(data: bytes, num_clusters: int, threshold: float, threads: int) -> list[tuple[float, float, int]]:
    import numpy as np

    samples = np.frombuffer(data, dtype=np.float32)
    if len(samples) < MIN_SAMPLES or not samples.any():
        return []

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
    turns = sherpa_onnx.OfflineSpeakerDiarization(config).process(samples).sort_by_start_time()
    return [(round(turn.start, 3), round(turn.end, 3), turn.speaker) for turn in turns]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-clusters", type=int, default=-1, help="Number of speakers; -1 to use the threshold")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    try:
        # Under memory pressure the kernel should kill this process rather than the web service
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
    turns = diarize(sys.stdin.buffer.read(), args.num_clusters, args.threshold, args.threads)
    print(json.dumps(turns))


if __name__ == "__main__":
    main()
