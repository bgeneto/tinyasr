# tinyasr-service with speaker diarization, for the CPU (target cpu) or an NVIDIA GPU (target gpu, linux/amd64 only).
# Nothing is downloaded at run time for diarization, nor for the Brazilian Portuguese model.
ARG BASE_IMAGE=onerahmet/tinyasr-service:0.1.0@sha256:32e99c903966b3aa0967403609f143fb8e827e4d866a375e5dfebc775afcbb09
# Where the files of the Brazilian Portuguese model are downloaded from, when the image is built
ARG PTBR_URL=https://github.com/bgeneto/tinyasr/releases/download/pt-br-v1

FROM ${BASE_IMAGE} AS pip
RUN /usr/local/bin/python -m venv /tmp/pip

FROM pip AS deps
COPY requirements.txt /tmp/requirements.txt
RUN /tmp/pip/bin/pip install --no-cache-dir --require-hashes --only-binary=:all: --target /deps -r /tmp/requirements.txt \
    && rm -rf /deps/bin \
    && /usr/local/bin/python -m compileall -q /deps

FROM ${BASE_IMAGE} AS models
ADD --checksum=sha256:08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1 \
    https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/52a432672732425e4c19765b9fec9b5810e6f4ba/Nemotron-3-Diarization.q8_0.gguf \
    /models/nemotron.gguf
ADD --checksum=sha256:24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488 \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 \
    /tmp/segmentation.tar.bz2
# "recongition" is how the release is really named
ADD --checksum=sha256:ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx \
    /models/embedding.onnx
# The base has no bzip2 program, so Python unpacks the two files that are needed
RUN /usr/local/bin/python -c "import tarfile; \
tar = tarfile.open('/tmp/segmentation.tar.bz2'); \
[open('/models/' + new, 'wb').write(tar.extractfile('sherpa-onnx-pyannote-segmentation-3-0/' + old).read()) \
for old, new in (('model.onnx', 'segmentation.onnx'), ('LICENSE', 'segmentation.LICENSE'))]" \
    && chmod -R u=rwX,go=rX /models

# TinyASR adapted to Brazilian Portuguese: int8 for the CPU, which the GPU falls back to, and fp16 ONNX for the GPU
FROM ${BASE_IMAGE} AS ptbr
ARG PTBR_URL
ADD --checksum=sha256:66d52d0338d83f235b84fc8a117f97cba69680ddad10574886b1f1285e1e828e \
    ${PTBR_URL}/pt-br.tzf /opt/pt-br/pt-br.tzf
RUN chmod -R u=rwX,go=rX /opt/pt-br

FROM ${BASE_IMAGE} AS ptbr-onnx
ARG PTBR_URL
ADD --checksum=sha256:68a0a0776fc0011efe7da9def6852d6d0ebbfb308517e942dd29e567b48d8e7a \
    ${PTBR_URL}/pt-br-onnx.tar /tmp/pt-br-onnx.tar
RUN /usr/local/bin/python -c "import tarfile; tarfile.open('/tmp/pt-br-onnx.tar').extractall('/onnx', filter='data')" \
    && chmod -R u=rwX,go=rX /onnx

# NeMo-Speech.cpp, which runs the Nemotron diarization model
FROM ${BASE_IMAGE} AS nemo-cpu-amd64
ADD --checksum=sha256:1cb7836283671914dc3148dba30ddf56a213a02309db26441856643fa4e82739 \
    https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.4.0/nemo-speech-0.4.0-linux-x86_64-cpu.tar.gz /tmp/nemo.tar.gz

FROM ${BASE_IMAGE} AS nemo-cpu-arm64
ADD --checksum=sha256:e8d6b3bf345ff29b2d635429782db5dc1fd47ff54161ec0b1014f9ec26ff7996 \
    https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.4.0/nemo-speech-0.4.0-linux-aarch64-cpu.tar.gz /tmp/nemo.tar.gz

FROM ${BASE_IMAGE} AS nemo-cuda-amd64
ADD --checksum=sha256:09197f337c7b9c93fc1c107f558e2cf49a0828ddd233aac4d26389fd1e0bd399 \
    https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.4.0/nemo-speech-0.4.0-linux-x86_64-cuda.tar.gz /tmp/nemo.tar.gz

FROM nemo-cpu-${TARGETARCH} AS nemo-cpu
COPY unpack_nemo.py /tmp/
RUN /usr/local/bin/python /tmp/unpack_nemo.py /tmp/nemo.tar.gz /opt/nemo

FROM nemo-cuda-${TARGETARCH} AS nemo-cuda
COPY unpack_nemo.py /tmp/
# ONNX Runtime uses the CUDA libraries too, but must not see the other ones, such as libstdc++
RUN /usr/local/bin/python /tmp/unpack_nemo.py /tmp/nemo.tar.gz /opt/nemo \
    && mkdir -p /opt/cuda/lib && mv /opt/nemo/lib/libcu*.so.* /opt/cuda/lib/

# ONNX Runtime, which runs TinyASR on the GPU
FROM pip AS deps-cuda
COPY requirements-cuda.txt /tmp/requirements.txt
# libcudnn_adv is large and not used by these models
RUN /tmp/pip/bin/pip install --no-cache-dir --no-deps --require-hashes --only-binary=:all: --target /deps -r /tmp/requirements.txt \
    && mkdir -p /opt/cuda/lib && mv /deps/nvidia/*/lib/lib*.so.* /opt/cuda/lib/ && rm /opt/cuda/lib/libcudnn_adv.so.* \
    && mkdir /opt/cuda/licenses && for info in /deps/nvidia_*.dist-info; do cp -r "$info" /opt/cuda/licenses/; done \
    && rm -rf /deps/bin /deps/nvidia /deps/nvidia_*.dist-info /deps/onnxruntime/capi/libonnxruntime_providers_tensorrt.so \
    && /usr/local/bin/python -m compileall -q /deps

FROM ${BASE_IMAGE} AS source
COPY tinyasr_diarize /source/tinyasr_diarize
RUN /usr/local/bin/python -m compileall -q /source && chmod -R u=rwX,go=rX /source

FROM ${BASE_IMAGE} AS common
COPY --from=deps /deps /app/.venv/lib/python3.12/site-packages
COPY --from=models /models /opt/diarization/models
COPY --from=ptbr /opt/pt-br /opt/pt-br
ENTRYPOINT ["/app/.venv/bin/python", "-m", "tinyasr_diarize"]

FROM common AS gpu
COPY --from=ptbr-onnx /onnx /opt/pt-br/onnx
COPY --from=nemo-cuda /opt/cuda /opt/cuda
COPY --from=nemo-cuda /opt/nemo /opt/nemo
COPY --from=deps-cuda /opt/cuda /opt/cuda
COPY --from=deps-cuda /deps /app/.venv/lib/python3.12/site-packages
ENV DEVICE=gpu LD_LIBRARY_PATH=/opt/cuda/lib
COPY --from=source /source /app

# For a .env with DEVICE=cuda, as it was called before
FROM gpu AS cuda

FROM common AS cpu
COPY --from=nemo-cpu /opt/nemo /opt/nemo
ENV DEVICE=cpu
COPY --from=source /source /app
