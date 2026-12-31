"""Unpacks from a NeMo-Speech.cpp release what diarization needs: the ASR library, its dependencies and the licences."""

import sys
import tarfile
from pathlib import Path

LIBRARIES = {
    "libnemo_speech_asr_c.so.3", "libnemo_speech_asr.so", "libnemo_speech_speechlm.so",
    "libnemo_speech_text_normalization.so", "libllama.so.1", "libggml.so.1", "libggml-base.so.1", "libggml-cpu.so.1",
    "libggml-cuda.so.1", "libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12",
    "libstdc++.so.6", "libgcc_s.so.1", "libgomp.so.1",
}  # fmt: skip

archive, target = sys.argv[1], Path(sys.argv[2])
with tarfile.open(archive) as tar:
    for member in tar.getmembers():
        path = Path(*Path(member.name).parts[1:])
        if path.parent == Path("lib") and path.name in LIBRARIES or path.parts[:2] == ("share", "licenses"):
            source = tar.extractfile(member)  # follows symbolic links; None for a directory
            if source:
                (target / path).parent.mkdir(parents=True, exist_ok=True)
                (target / path).write_bytes(source.read())
                (target / path).chmod(0o644)
