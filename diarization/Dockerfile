# tinyasr-service with speaker diarization (sherpa-onnx, on the CPU). Nothing is downloaded at run time for it.
ARG BASE_IMAGE=onerahmet/tinyasr-service:0.1.0@sha256:32e99c903966b3aa0967403609f143fb8e827e4d866a375e5dfebc775afcbb09

FROM ${BASE_IMAGE} AS deps
COPY requirements.txt /tmp/requirements.txt
RUN /usr/local/bin/python -m venv /tmp/pip \
    && /tmp/pip/bin/pip install --no-cache-dir --require-hashes --only-binary=:all: --target /deps -r /tmp/requirements.txt \
    && rm -rf /deps/bin \
    && /usr/local/bin/python -m compileall -q /deps

FROM ${BASE_IMAGE} AS models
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

FROM ${BASE_IMAGE} AS source
COPY tinyasr_diarize /source/tinyasr_diarize
RUN /usr/local/bin/python -m compileall -q /source && chmod -R u=rwX,go=rX /source

FROM ${BASE_IMAGE}
COPY --from=deps /deps /app/.venv/lib/python3.12/site-packages
COPY --from=models /models /opt/diarization/models
COPY --from=source /source /app
ENTRYPOINT ["/app/.venv/bin/python", "-m", "tinyasr_diarize"]
