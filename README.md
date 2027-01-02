# TinyASR speech-to-text with Docker Compose

A private, OpenAI-compatible speech-to-text endpoint that runs on your own machine, on the CPU or an
[NVIDIA GPU](#gpu), with optional [speaker diarization](#speaker-diarization) (who speaks when). Portuguese is
transcribed with a [model adapted to Brazilian Portuguese](#brazilian-portuguese).

The server is [ahmetoner/tinyasr-service](https://github.com/ahmetoner/tinyasr-service), and the recognition engine
is [TinyASR](https://github.com/dkaraush/tinyasr) by Telegram. This repository holds the deployment configuration and,
in `diarization/`, the code that adds diarization and GPU support. The image is built locally from the published
tinyasr-service image, pinned by digest, plus [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp),
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), the diarization models and the Brazilian Portuguese model: 654 MB
for the CPU and 3.67 GB for an NVIDIA GPU, against 379 MB for the published image. The first `docker compose up` builds
it.

## Requirements

- Docker Engine 25 or newer
- Docker Compose 2.20 or newer
- An amd64 or arm64 host; a GPU is optional, and [has requirements of its own](#gpu)
- Internet access on the first start, to pull the base image, build the image and download the speech models
- `curl` and `openssl` for the commands below

## Quick start

Run these in the repository directory:

```bash
cp .env.example .env
sed -i.bak "s/^API_KEY=\$/API_KEY=$(openssl rand -hex 32)/" .env && rm .env.bak
chmod 600 .env
docker compose up -d --wait
./scripts/smoke-test.sh
```

The second command fills the empty `API_KEY=` line with a random key. Compose refuses to start without one.

The default configuration serves English and [Brazilian Portuguese](#brazilian-portuguese) on `http://127.0.0.1:9000`.
To use other languages, set `ASR_LANGUAGES` in `.env` before starting.

The smoke test checks health, that a request without a key is rejected, and the model list. Give it an audio file to
also transcribe it:

```bash
./scripts/smoke-test.sh audio.mp3
```

To use an NVIDIA GPU, after checking what [the host needs](#gpu):

```bash
sed -i.bak 's/^DEVICE=cpu$/DEVICE=gpu/' .env && rm .env.bak
docker compose up -d --build --wait
```

## Usage

Load the key into a shell variable. This reads one line of `.env` without executing the file:

```bash
export TINYASR_KEY="$(sed -n 's/^API_KEY=//p' .env)"
```

In the examples, replace `audio.mp3` with your file, and `9000` with your `HOST_PORT` if you changed it. Any audio or
video format that FFmpeg can decode is accepted.

### OpenAI-compatible API

The `model` field is required, but any value is accepted: the language decides which model is used. Send the key as
`Authorization: Bearer <key>` or in the `X-API-Key` header.

Plain JSON:

```bash
curl -sS http://127.0.0.1:9000/v1/audio/transcriptions \
  -H "Authorization: Bearer $TINYASR_KEY" \
  -F model=whisper-1 \
  -F file=@audio.mp3
```

SRT subtitles (`vtt` and `text` work the same way):

```bash
curl -sS http://127.0.0.1:9000/v1/audio/transcriptions \
  -H "Authorization: Bearer $TINYASR_KEY" \
  -F model=whisper-1 \
  -F file=@audio.mp3 \
  -F response_format=srt \
  -o audio.srt
```

Word timestamps (add `-F "timestamp_granularities[]=segment"` to get segments as well):

```bash
curl -sS http://127.0.0.1:9000/v1/audio/transcriptions \
  -H "Authorization: Bearer $TINYASR_KEY" \
  -F model=whisper-1 \
  -F file=@audio.mp3 \
  -F response_format=verbose_json \
  -F "timestamp_granularities[]=word"
```

Streaming returns server-sent events: a `transcript.text.delta` for each segment as it is recognized, then a
`transcript.text.done` with the full text. The file is still uploaded in full first, and `response_format` does not
apply, except for `diarized_json` (see [Speaker diarization](#speaker-diarization)).

```bash
curl -sS -N http://127.0.0.1:9000/v1/audio/transcriptions \
  -H "Authorization: Bearer $TINYASR_KEY" \
  -F model=whisper-1 \
  -F file=@audio.mp3 \
  -F stream=true
```

The request also accepts `prompt` and `keywords[]` for names and rare terms that occur in the audio. `temperature` and
other unlisted OpenAI fields are ignored.

### Python

Save as `transcribe.py`:

```python
import os

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key=os.environ["TINYASR_KEY"])

with open("audio.mp3", "rb") as audio:
    result = client.audio.transcriptions.create(model="whisper-1", file=audio)
print(result.text)
```

Then, in the shell where `TINYASR_KEY` is exported:

```bash
python3 -m venv .venv
.venv/bin/pip install openai
.venv/bin/python transcribe.py
```

Other applications that accept an OpenAI base URL for speech-to-text use `http://<host>:9000/v1` and the model
`whisper-1`. The default loopback address is reachable only from the host itself:

- **Another container on the same host:** attach it to the external network `tinyasr_default` and use
  `http://tinyasr:9000/v1`. No port needs to be exposed.
- **Another machine:** see [Exposing the service](#exposing-the-service).

### Naming the language or detecting it

Each request is transcribed in one language. Without `language`, the service detects it with its language
identification model, choosing only among `ASR_LANGUAGES`. Audio in a language that is not in the list is therefore
transcribed as one that is. With a single enabled language, there is nothing to detect.

Name the language when you know it. Codes such as `pt` or `en-US` and English names such as `portuguese` are accepted:

```bash
curl -sS http://127.0.0.1:9000/v1/audio/transcriptions \
  -H "Authorization: Bearer $TINYASR_KEY" \
  -F model=whisper-1 \
  -F file=@audio.mp3 \
  -F language=pt
```

A language that is not enabled is rejected. To narrow detection for one request instead, repeat
`-F "languages[]=<code>"` for each candidate. Very short clips can be too short to detect, which gives an empty
transcript; name the language for those.

### MCP

The service is also a Model Context Protocol server at `/mcp`, with the tools `transcribe`, `detect_language` and
`list_languages`. To add it to Claude Code:

```bash
claude mcp add --transport http tinyasr http://127.0.0.1:9000/mcp \
  --header "Authorization: Bearer $TINYASR_KEY"
```

Claude Code saves the header, including the key, in its configuration.

Over HTTP, the tools take an `http(s)` URL of a media file or a base64 data URI, not a local file path. URLs that lead
to private or local network addresses are refused unless `MCP_ALLOW_PRIVATE_URLS=true`. Set `MCP_ENABLED=false` to
turn the endpoint off.

### Whisper ASR Webservice endpoints

`/asr` and `/detect-language` are compatible with
[Whisper ASR Webservice](https://github.com/ahmetoner/whisper-asr-webservice). The upload field is `audio_file`, and
options are query parameters.

```bash
curl -sS "http://127.0.0.1:9000/asr?output=srt&language=en" \
  -H "X-API-Key: $TINYASR_KEY" \
  -F audio_file=@audio.mp3
```

```bash
curl -sS http://127.0.0.1:9000/detect-language \
  -H "X-API-Key: $TINYASR_KEY" \
  -F audio_file=@audio.mp3
```

`/asr` takes `output` (`txt`, the default, `json`, `vtt`, `srt` or `tsv`), `language`, `initial_prompt`,
`word_timestamps` (affects `json`) and `encode` (`false` for raw 16 kHz mono 16-bit PCM). `task` can only be
`transcribe`. `diarize`, `min_speakers` and `max_speakers` are described under
[Speaker diarization](#speaker-diarization). `vad_filter` and other unlisted parameters are ignored.

### Interactive documentation

Open `http://127.0.0.1:9000/docs` in a browser and use **Authorize** to enter the key. The OpenAPI schema is at
`/openapi.json`. The full upstream documentation is at <https://ahmetoner.github.io/tinyasr-service>; it describes the
image on its own, so some defaults differ from this repository and diarization is not covered.

## Brazilian Portuguese

For Portuguese, the service uses TinyASR's model for English, Spanish, Italian and Portuguese, trained further on
Brazilian Portuguese. It is built into the image: the build downloads it from the
[`pt-br-v1` release](https://github.com/bgeneto/tinyasr/releases/tag/pt-br-v1) and checks its SHA-256, int8 for the CPU
and fp16 ONNX for the GPU. Only Portuguese uses it. The other languages keep TinyASR's own models, so enabling Spanish
or Italian as well loads one model more than with the original.

To use TinyASR's own model for Portuguese instead, as before, set this in `.env` and run `docker compose up -d --wait`:

```text
ASR_PT_MODEL=original
```

European Portuguese (pt-PT) was not a target and has not been evaluated.

Change in word error rate compared with the original model (negative is better). The changes are relative, not
percentage points, and were measured with the default beam size:

| Brazilian Portuguese audio | CPU, int8 | GPU, fp16 |
|----------------------------|-----------|-----------|
| Interviews | −7.5% | −8.3% |
| Podcasts | −7.9% | −8.3% |
| Science lectures | −10.4% | −8.3% |
| Read speech | −11.4% | −9.7% |

The science lectures have no human transcripts; their reference was written by other speech models.

## GPU

`DEVICE` selects where to compute: `cpu`, the default, or `gpu`, for an NVIDIA GPU. Each has its own image: 654 MB for
`cpu` and 3.67 GB for `gpu`. The CUDA image is only built if you select it.

For `gpu`, the host needs:

- An amd64 processor
- The NVIDIA driver, able to run CUDA 12
- The NVIDIA Container Toolkit

No CUDA installation is needed on the host. Set these in `.env`:

```text
DEVICE=gpu
GPU_ID=0
```

`GPU_ID` is the number (0, 1, 2 and so on) or the UUID of the GPU, as shown by `nvidia-smi -L`. After changing
`DEVICE`, rebuild and apply:

```bash
docker compose up -d --build --wait
```

If `GPU_ID` names no GPU, Docker refuses to start the container. Without a usable GPU, the service exits with an error
that starts with `Error: DEVICE=gpu, but no NVIDIA GPU is usable`. It does not silently run on the CPU.

CUDA has been measured on an RTX 3090 under WSL2 only.

### What runs on the GPU

With `DEVICE=gpu`, one service uses both the GPU and the CPU:

| Work | Runs on |
|------|---------|
| Diarization with `nemotron` | GPU |
| Transcription in English, Russian, Ukrainian, Spanish, Italian, Portuguese, French and German | GPU |
| Transcription in other languages | CPU |
| Requests with a prompt, keywords or a beam size above 1 | CPU |
| Diarization with `sherpa`, including [a forced number of speakers](#speaker-diarization) | CPU |

If the GPU fails in the middle of a request, for example because its memory is full, the rest of the work is done on
the CPU, and the log has a warning. The next request tries the GPU again. Only the first speech model must fit: if it
cannot be loaded on the GPU, the service does not start.

The model format depends on the device: the int4 models of TinyASR on the CPU, and fp16 ONNX models from
[istupakov/tinyasr-onnx](https://huggingface.co/istupakov/tinyasr-onnx) on the GPU. These are downloaded at startup or
on first use, into the same volume. The [Brazilian Portuguese model](#brazilian-portuguese) is the exception: it is int8
on the CPU and fp16 ONNX on the GPU, and comes in the image.

### GPU memory

Memory used by transcription with one model, at the default `GPU_BATCH_SIZE`:

| State | GPU memory |
|-------|------------|
| While transcribing | 3 to 5 GB |
| Held afterwards, with `GPU_IDLE_TIMEOUT=0` | the same |
| After `GPU_IDLE_TIMEOUT` | 0.46 GB |
| After `MODEL_IDLE_TIMEOUT` | 0.28 GB |

English and Portuguese, the default languages, are in two different models, each of which holds its own memory: 6.3 GB
for both, and 0.65 GB after `GPU_IDLE_TIMEOUT`. With a diarization at the same time, the peak was 7.7 GB.

- `GPU_IDLE_TIMEOUT` (default `0`, off; up to 86400 seconds) frees the working memory after that long without
  transcriptions. The model stays loaded, and the next request takes about 0.05 s longer.
- `MODEL_IDLE_TIMEOUT` also unloads the model. The next request takes about 2 s longer. About 0.3 GB stay in use by the
  CUDA context.
- `GPU_BATCH_SIZE` (default `4`, 1 to 64) is how many pieces of up to 20 s are transcribed at once. With 8, an
  hour of audio took about a quarter less time, and both models 7.8 GB, or 10.4 GB with a diarization at the same time.

For a GPU with 16 GB or more, these are good settings. The memory is there for other programs whenever the service is
idle:

```text
DEVICE=gpu
GPU_ID=0
GPU_BATCH_SIZE=8
GPU_IDLE_TIMEOUT=60
```

Diarization runs in a process of its own and takes about 1.4 GB of GPU memory, only while it runs.

### Transcription on the CPU and the GPU

104 minutes of audio: Portuguese and English read speech from FLEURS, joined into long files, and three AMI meetings.
Measured with TinyASR's own models, which for Portuguese means `ASR_PT_MODEL=original`.

| Word error rate (lower is better) | CPU, int4 | GPU, fp16 |
|-----------------------------------|-----------|-----------|
| Portuguese (FLEURS) | 6.8% | 7.1% |
| English (FLEURS) | 9.7% | 9.7% |
| ES2004a (AMI) | 27.5% | 28.6% |
| IS1009b (AMI) | 24.6% | 24.1% |
| EN2002a (AMI) | 36.3% | 35.8% |
| Time for all 104 minutes | 47.7 s | 15.1 s |

For most words, the start time from the GPU is within about 0.1 s of the CPU's. End times are less exact.

## Speaker diarization

Diarization labels who speaks when. It runs only for requests that ask for it. `DIARIZATION_ENGINE` selects how:

| Engine | What it is |
|--------|------------|
| `nemotron`, the default | NVIDIA Nemotron-3-Diarization, run by NeMo-Speech.cpp on the CPU or GPU. At most 8 speakers. |
| `sherpa` | sherpa-onnx with pyannote segmentation and WeSpeaker embeddings. CPU only, much slower, no limit on speakers. |

On `/v1/audio/transcriptions`, set `response_format=diarized_json`:

```bash
curl -sS http://127.0.0.1:9000/v1/audio/transcriptions \
  -H "Authorization: Bearer $TINYASR_KEY" \
  -F model=whisper-1 \
  -F file=@audio.mp3 \
  -F response_format=diarized_json
```

Leave `min_speakers` and `max_speakers` out at first. Use them if the number of speakers found is wrong, or if there may
be more than 8 people. For exactly two people, for example, add `-F min_speakers=2 -F max_speakers=2`.

A shortened, invented response:

```json
{
  "task": "transcribe",
  "duration": 6.4,
  "text": "Shall we start? Yes, I have the figures here.",
  "segments": [
    {"type": "transcript.text.segment", "id": "seg_001", "start": 0.48, "end": 1.6,
     "text": "Shall we start?", "speaker": "A"},
    {"type": "transcript.text.segment", "id": "seg_002", "start": 2.24, "end": 5.92,
     "text": "Yes, I have the figures here.", "speaker": "B"}
  ],
  "usage": {"type": "duration", "seconds": 7}
}
```

- Speakers are labelled `A`, `B` and so on, in order of first appearance.
- `min_speakers` and `max_speakers` are optional. Only `sherpa` can be told a number of speakers, so it does every run
  that needs one:
  - Equal values force that number, and `sherpa` diarizes directly.
  - With other limits, the chosen engine estimates the number. Only if it is outside the limits does `sherpa` diarize
    again, which takes correspondingly longer.
- With `nemotron`, forcing the number therefore takes much more time, also with `DEVICE=gpu`.
- With `stream=true`, the events are one `transcript.text.segment` per segment, then `transcript.text.done`; there are
  no `transcript.text.delta` events.
- Without streaming, no response bytes arrive until diarization ends, so clients and proxies need long timeouts.
- With `stream=true`, a `: keep-alive` comment is sent every 10 seconds until the results are ready, which SSE clients
  ignore. Use it behind proxies with a fixed time limit, such as Cloudflare. An error after the first 10 seconds
  arrives as an `error` object in the stream, because the status `200` has already been sent. If the client
  disconnects, its diarization is stopped.

With the `openai` client set up as under [Python](#python), pass the speaker limits through `extra_body`:

```python
with open("audio.mp3", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio,
        response_format="diarized_json",
        extra_body={"min_speakers": 2, "max_speakers": 4},
    )
for segment in result.segments:
    print(f"{segment.speaker}: {segment.text}")
```

On `/asr`, add `diarize=true`, and optionally `min_speakers` and `max_speakers`. Every output format then carries
`SPEAKER_00`, `SPEAKER_01` and so on:

```bash
curl -sS "http://127.0.0.1:9000/asr?diarize=true&output=srt&min_speakers=2&max_speakers=4" \
  -H "X-API-Key: $TINYASR_KEY" \
  -F audio_file=@audio.mp3
```

### Accuracy and speed

Diarization error rate (lower is better). It rates who speaks when, not the words. `nemotron` is measured on the CPU,
and `sherpa` at the default `DIARIZATION_THRESHOLD` of 0.85.

| Recording | People | `nemotron` found | `nemotron` error rate | `sherpa` found | `sherpa` error rate | `sherpa` error rate, number given |
|-----------|--------|------------------|-----------------------|----------------|---------------------|-----------------------------------|
| ES2004a (AMI) | 4 | 4 | 14.4% | 6 | 14.1% | 12.1% |
| IS1009b (AMI) | 4 | 4 | 2.8% | 4 | 4.3% | 4.3% |
| rpkso (VoxConverse) | 5 | 5 | 0.9% | 5 | 3.5% | 3.5% |
| ygrip (VoxConverse) | 7 | 7 | 0.4% | 5 | 1.8% | 1.6% |
| qadia (VoxConverse) | 8 | 8 | 0.9% | 7 | 6.3% | 6.3% |
| mjmgr (VoxConverse) | 9 | 8 | 0.5% | 6 | 2.8% | 3.1% |
| All six | | | 4.5% | | 6.3% | 5.8% |

NVIDIA trained Nemotron on VoxConverse, so only the AMI rows are a fair test for it: 7.8% for the two together. On the
GPU, its results are nearly the same: 4.9% for all six, with 7 speakers found in qadia.

The automatic count of `sherpa` was exact in only 2 of 6, so do not rely on it for large groups.

Scored with pyannote.metrics, with a 0.25 s collar on each side and overlapping speech included. The AMI meetings are
limited to their first 15 minutes. The VoxConverse clips are the shortest test clips of 4 to 10 minutes with 5, 7, 8
and 9 speakers, chosen before scoring. The threshold of `sherpa` had been chosen before, on other samples, and was not
tuned to these recordings.

Speed:

| Test | `nemotron`, 4 CPU threads | `nemotron`, GPU | `sherpa`, 4 CPU threads |
|------|---------------------------|-----------------|-------------------------|
| Diarizing 15 minutes of audio | 17 s | 1.2 s | not measured |
| 12-minute meeting with diarization, end to end in the container | 22 s | 2.5 s | 1.5 to 2 minutes |
| 1 hour of meetings with diarization, end to end in the container | 1 min 50 s | 11 s | 7 to 7.5 minutes |

`sherpa` diarizes 2 minutes of audio in 9.9 s, 8.1 s and 6.8 s with 4, 8 and 12 threads. Transcribing the 12-minute
meeting alone takes 8 s on the CPU.

One diarization runs at a time by default (`DIARIZATION_CONCURRENCY`); the others wait, each holding a
`MAX_PENDING_REQUESTS` slot. It runs in a separate process, because `sherpa` blocks all other Python threads while it
works, and ending the process gives back all its memory, also on the GPU.

## Configuration

Settings are read from `.env`. After changing it, apply with `docker compose up -d --wait`
(`docker compose restart` does not pick up changes). A changed `TINYASR_IMAGE` or `DEVICE` also needs `--build`.

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | required | Key that clients must send. |
| `ASR_LANGUAGES` | `en,pt` | Comma-separated languages, loaded at startup, and the candidates for detection. Models not in the image are downloaded then. Set but empty enables all 73, each loaded on first use. |
| `ASR_PT_MODEL` | `pt-br` | Model for Portuguese: `pt-br`, [adapted to Brazilian Portuguese](#brazilian-portuguese), or `original`, TinyASR's own. |
| `DEVICE` | `cpu` | Where to compute: `cpu`, or `gpu` for an NVIDIA [GPU](#gpu). |
| `GPU_ID` | `0` | With `gpu`, the number or UUID of the GPU, as shown by `nvidia-smi -L`. |
| `BIND_ADDRESS` | `127.0.0.1` | Host address the port is published on. |
| `HOST_PORT` | `9000` | Published port. |
| `MAX_UPLOAD_SIZE_MB` | `100` | Largest accepted upload; `0` removes the limit. |
| `MAX_PENDING_REQUESTS` | `4` | Transcription and detection requests handled at once; more get `503`. `0` removes the limit. |
| `MEMORY_LIMIT` | empty | Container memory limit, without swap. Empty means `4g` with `DEVICE=cpu` and `6g` with `gpu`. See [Sizing](#sizing). |
| `TMP_SIZE` | `1g` | Size of the in-memory `/tmp` that holds uploads. |
| `ASR_CPU_THREADS` | empty | CPU threads per model. Empty means the number of cores, at most 4. |
| `ASR_BEAM_SIZE` | `1` | Beam width. Higher values are slower, run on the CPU and can drop speech; see [Limitations](#limitations). |
| `ASR_PARAGRAPHS` | `true` | Split long transcripts into paragraphs. |
| `ASR_MAX_LOADED_MODELS` | `4` | Speech models kept in memory, about 50 MB each on the CPU; `0` means no limit. |
| `MODEL_IDLE_TIMEOUT` | `0` | Seconds without requests before a model is unloaded; `0` keeps models loaded. |
| `GPU_IDLE_TIMEOUT` | `0` | Seconds, up to 86400, without transcriptions before the GPU's working memory is freed; `0` turns this off. See [GPU memory](#gpu-memory). |
| `GPU_BATCH_SIZE` | `4` | Pieces of audio transcribed at once on the GPU, 1 to 64. |
| `DIARIZATION_ENABLED` | `true` | Allow diarization requests. |
| `DIARIZATION_ENGINE` | `nemotron` | `nemotron` or `sherpa`; see [Speaker diarization](#speaker-diarization). |
| `DIARIZATION_THREADS` | `4` | CPU threads per diarization. More than 4 have no effect on `nemotron`. |
| `DIARIZATION_THRESHOLD` | `0.85` | Only for `sherpa`: how different two voices must be to count as two speakers, above 0 and at most 1. Lower it if speakers are merged, raise it if one is split. Not used when the number of speakers is forced. |
| `DIARIZATION_CONCURRENCY` | `1` | Diarizations run at once; further ones wait. |
| `DIARIZATION_TIMEOUT` | `1800` | Seconds after which a diarization is stopped. Waiting for a turn does not count. |
| `MCP_ENABLED` | `true` | Serve MCP at `/mcp`. |
| `MCP_ALLOW_PRIVATE_URLS` | `false` | Let MCP clients pass URLs on private networks. |
| `CORS_ALLOW_ORIGINS` | empty | Comma-separated browser origins allowed to call the API. |
| `ROOT_PATH` | empty | URL prefix, such as `/tinyasr`, when a reverse proxy serves under it and strips it. |
| `HF_ENDPOINT` | empty | Hugging Face mirror for model downloads. |
| `SUBTITLE_MAX_LINE_WIDTH` | empty | Characters per subtitle line. Takes effect only with the line count. |
| `SUBTITLE_MAX_LINE_COUNT` | empty | Lines per subtitle. Takes effect only with the line width. |
| `SUBTITLE_HIGHLIGHT_WORDS` | `false` | Underline the current word in SRT and VTT. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |
| `TINYASR_IMAGE` | 0.1.0, pinned by digest | Base image that the service image is built from. |

## Security

What the Compose file does:

- Runs the server as UID 10001 with a read-only root filesystem, all capabilities dropped and `no-new-privileges`.
- Limits memory and the number of processes, and rotates logs.
- Requires an API key and, by default, publishes the port on loopback only.
- Uses a one-shot `cache-init` container, with no network and only the `CHOWN` capability, to give the model volume to
  that user.

`/health`, `/docs` and `/openapi.json` are public. The transcription, detection, model and MCP endpoints require the key.

### Exposing the service

The server speaks plain HTTP, so the key and the audio travel unencrypted. Before other machines use it, put a TLS
reverse proxy in front and keep `BIND_ADDRESS=127.0.0.1`. A minimal Caddyfile for Caddy installed on the same host,
with your own domain name:

```text
asr.example.com {
	request_body {
		max_size 100MiB
	}
	reverse_proxy 127.0.0.1:9000
}
```

- **Upload size:** the server receives a request body before it checks the key or the pending-request limit, so anyone
  who can reach it can make it take uploads. The proxy is the place to limit unauthenticated uploads: cap the body size
  there, matching `MAX_UPLOAD_SIZE_MB`, and restrict who can connect if the service does not need to be public.
- **Streaming:** Caddy passes server-sent events through as they arrive. Other proxies may buffer them; with nginx, set
  `proxy_buffering off`, and also raise `client_max_body_size` and, for long files, `proxy_read_timeout`.
- **Diarization:** without `stream=true`, no response bytes arrive until it ends, so proxy read timeouts must cover the
  whole request, including the wait for other diarizations.
- **Cloudflare:** its proxy gives up with error `524` after
  [125 seconds](https://developers.cloudflare.com/fundamentals/reference/connection-limits/) without a response, which
  only Enterprise plans can change. Use `stream=true` for diarization. Uploads are limited to 100 MB on Free and Pro.

Setting `BIND_ADDRESS=0.0.0.0` publishes the unencrypted port on all IPv4 interfaces. Ports published by Docker bypass
`ufw` rules, so `ufw` will not protect it.

On Docker Engine older than 28.0, hosts on the same local network segment can reach ports published on `127.0.0.1`.
Upgrade Docker if you do not trust that network. The API key is required either way.

## Sizing

Transcription without diarization, measured once with the 0.1.0 image on an x86-64 machine; your hardware will
differ:

| Test | Result |
|------|--------|
| First start, including downloads for `en,pt`, without the image build | 14 s |
| 30 minutes of audio, 4 threads | 15 s |
| Four such requests at once | 30 s, peak memory 1.27 GB |
| Fifth and sixth concurrent request | `503` |

Memory depends on the duration of the audio, not the size of the file. Each request keeps its decoded audio in memory,
about 230 MB per hour. A 100 MB upload can hold many hours:

| Audio bitrate | Audio in 100 MB | Decoded audio per request |
|---------------|-----------------|---------------------------|
| 128 kbit/s | about 1.8 hours | about 0.4 GB |
| 32 kbit/s | about 7 hours | about 1.7 GB |
| 16 kbit/s | about 14 hours | about 3.3 GB |

With diarization, the process that does it holds its own copy of the decoded audio. Total peak memory:

| Test | `nemotron`, CPU | `nemotron`, GPU | `sherpa`, CPU |
|------|-----------------|-----------------|---------------|
| 12 minutes of audio | 540 MB | 2.0 GB | 660 MB |
| 1 hour of audio | 1.7 GB | 3.0 GB | 1.9 GB |
| Four 1-hour files at once | 2.8 GB | 4.4 GB | 2.8 GB |
| Default `MEMORY_LIMIT` | 4 GB | 6 GB | 4 GB |

This is the memory of the host, of which the CUDA libraries need a good part. For the memory of the GPU itself, see
[GPU memory](#gpu-memory). With too little host memory, the kernel stops the diarization process. With `nemotron` on the
GPU, the diarization is then repeated on the CPU, so the only sign is a warning in the log and a longer wait: with a
limit of 4 GB, four 1-hour files took 111 s on the GPU instead of 48 s.

With the defaults, four simultaneous 7-hour recordings would exceed the limit. When choosing limits:

- Keep `MEMORY_LIMIT` well above `MAX_PENDING_REQUESTS` x longest audio in hours x 230 MB. Models and processing need
  memory too (the measured peak was well above the decoded audio alone), and so do the files in `/tmp`.
- For long, low-bitrate recordings, lower `MAX_UPLOAD_SIZE_MB` or `MAX_PENDING_REQUESTS`, or raise `MEMORY_LIMIT`.
- On a CPU with 8 or more cores, `DIARIZATION_CONCURRENCY=2` helps if several diarizations often arrive together: four
  12-minute files took 45 s instead of 87 s. Leave it at 1 on the GPU: with 4, the four 1-hour files took 44 s instead
  of 48 s, but 8 GB of host memory.
- Leave `ASR_CPU_THREADS` empty. On 24 cores, 8, 12 or 24 threads were not faster than 4.
- Keep `TMP_SIZE` at least `MAX_PENDING_REQUESTS` x `MAX_UPLOAD_SIZE_MB`, and raise it with them.

## Operations

Status and logs:

```bash
docker compose ps
curl -sS http://127.0.0.1:9000/health
docker compose logs -f tinyasr
```

`/health` returns `503` with `{"status": "loading"}` while models load, then `{"status": "ok"}`.

### Upgrade

From `localhost/tinyasr-diarize:0.2.0`, run `git pull` and `docker compose up -d --wait`, which builds the new image.
Portuguese then uses the [Brazilian Portuguese model](#brazilian-portuguese); `ASR_PT_MODEL=original` keeps the earlier
one. The old images can be removed with `docker image rm`.

`DEVICE=gpu` was called `DEVICE=cuda`, which still works.

If you come from the service image `localhost/tinyasr-diarize:0.1.0`:

- Rebuild and apply with `docker compose up -d --build --wait`.
- The default diarization engine is different. `DIARIZATION_ENGINE=sherpa` restores the earlier behaviour.
- The old image can be removed with `docker image rm localhost/tinyasr-diarize:0.1.0`.

`TINYASR_IMAGE` is the base image that the service image is built from. Find the digest of the new release, replacing
`<version>`:

```bash
docker buildx imagetools inspect onerahmet/tinyasr-service:<version>
```

Set the tag and the `Digest` value in `.env`:

```text
TINYASR_IMAGE=onerahmet/tinyasr-service:<version>@sha256:<digest>
```

Then rebuild and apply:

```bash
docker compose up -d --build --wait
./scripts/smoke-test.sh audio.mp3
```

Diarization hooks into the internals of tinyasr-service, so test a new version before relying on it. The smoke test
does not cover diarization: also send a `diarized_json` request. The [tests](#tests) ignore `.env`; to run them
against the new release, change the default image in `compose.yaml`.

A new release can use new model versions and download them again, so keep internet access for this start. To roll back,
restore the previous value and run the same commands. After changes to `diarization/`, rebuild with `--build` too.

### Offline use

Models are stored in the `tinyasr_models` volume. After one successful start with `ASR_LANGUAGES` listing the languages
you need, the service restarts and transcribes without a network. With `ASR_LANGUAGES` empty, only the languages already
used are available offline. The diarization models are part of the image, so diarization works offline too. Building
the image needs a network.

The GPU's speech models are other files than the CPU's, so after setting `DEVICE=gpu`, start once while online. That
downloads the CPU's models too, for the requests that run [on the CPU](#what-runs-on-the-gpu).

### Removing and backup

Stop and remove the containers, keeping the downloaded models:

```bash
docker compose down
```

Also delete the models:

```bash
docker compose down -v
```

The volume needs no backup, because the models can be downloaded again. `.env` holds your key and settings.

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `401` | The key is missing or wrong. Reload `TINYASR_KEY`; if you edited `.env`, run `docker compose up -d --wait`. |
| `413` | The upload is larger than `MAX_UPLOAD_SIZE_MB`, or than the proxy allows. |
| `503` | `MAX_PENDING_REQUESTS` requests are already running (retry later), a model cannot be downloaded, or `/health` is still loading. |
| `400`, file cannot be read | The file cannot be decoded as audio, or contains none. |
| `400`, `There was an error parsing the body` | The form is malformed, or `/tmp` is full because of large or simultaneous uploads: raise `TMP_SIZE`. |
| `400` `unsupported_language` (`422` on `/asr`) | The language is not in `ASR_LANGUAGES`. |
| Compose refuses to start and names `API_KEY` | `.env` is missing or `API_KEY` is empty. See [Quick start](#quick-start). |
| Container keeps restarting | Read `docker compose logs tinyasr`. `Failed to load the models` usually means the download failed: check network and DNS access to Hugging Face, or set `HF_ENDPOINT`. A misspelled language or log level, or an invalid `GPU_*` or `DIARIZATION_*` value, also stops startup. |
| Docker does not start the container and reports `could not select device driver "nvidia"`, an unknown `nvidia` runtime or `unknown device` | The NVIDIA Container Toolkit is missing or not set up in Docker, or `GPU_ID` names no GPU: compare it with `nvidia-smi -L`. |
| The log says `Error: DEVICE=gpu, but no NVIDIA GPU is usable` | Check the NVIDIA driver, the NVIDIA Container Toolkit and `GPU_ID`, or set `DEVICE=cpu`. |
| The GPU's memory is full | Requests are finished on the CPU, more slowly, with a warning in the log. At startup, the first speech model must fit, or the service stops. Stop other programs that use the GPU, lower `GPU_BATCH_SIZE`, or set `GPU_IDLE_TIMEOUT`. |
| Requests are cut off and the container restarts | Possibly an out-of-memory kill. Check with `docker events --since 1h --until 0s --filter event=oom`; then see [Sizing](#sizing). |
| Passages are missing from the transcript | Set `ASR_BEAM_SIZE=1`. |
| `200` but the text is empty | `language` names a different language than the one spoken, the clip is too short to detect one, or there is no speech. |
| Transcript is in the wrong language | Add the language to `ASR_LANGUAGES`, or pass `language`. |
| Port already in use | Change `HOST_PORT`. |
| `400` `diarization_disabled` (`422` on `/asr`) | `DIARIZATION_ENABLED` is `false`. |
| `504` `diarization_timeout` | Diarization took longer than `DIARIZATION_TIMEOUT`. Raise it or send shorter audio. A `504` from a proxy, or `524` from Cloudflare, means its read timeout is too short: use `stream=true`. |
| Every path returns an empty `200` | The request does not reach the service. Check the proxy's hostname and upstream address. |
| `500` `diarization_failed` | Probably out of memory: only the diarization process is killed, and the service keeps running. `docker compose logs tinyasr` gives the reason; see [Sizing](#sizing). |
| One person is split into two, or two are merged | Pass `min_speakers` and `max_speakers`. With `DIARIZATION_ENGINE=sherpa`, you can instead change `DIARIZATION_THRESHOLD`: lower it if speakers are merged, raise it if one is split. |

## Limitations

- Diarization gives each word one speaker, also where people talk over each other.
- Speakers get labels, not names, and the labels do not carry over from one file to another.
- Very short interjections can be attributed to the wrong speaker.
- MCP does not diarize.
- Diarization has not been tested on ARM64.
- No translation.
- No realtime WebSocket or live microphone sessions. You upload a complete file; `stream=true` only streams the result.
- One language per request.
- Only NVIDIA GPUs are supported, not AMD or Intel ones.
- Beam width 4 can drop whole passages of fast speech ([dkaraush/tinyasr#91](https://github.com/dkaraush/tinyasr/issues/91)),
  so the default here is 1.

## Tests

```bash
scripts/test.sh                                  # everything
scripts/test.sh tests/unit                       # unit tests only, without Docker
scripts/test.sh -m "not slow"                    # leaves out the slow tests
TEST_DEVICE=gpu scripts/test.sh                 # everything, on the GPU
TEST_DEVICE=gpu TEST_GPU_ID=1 scripts/test.sh   # on the GPU numbered 1
```

The script needs Python 3.10 or newer. It installs the test dependencies and downloads public samples into
`tests/.cache`. `tests/unit/test_api.py`, `test_gpu.py` and `test_ptbr.py` need the server's own package, so they are
skipped among the unit tests and run inside the image by the integration tests. The tests on the GPU need several GB of
its memory.

The integration tests start separate Compose stacks, each with its own project name, port, key and volume, and remove
them afterwards, so the running service is untouched. They download the speech models again. They ignore `.env`, but
build the image under the same tag as the service's: if you override `TINYASR_IMAGE`, run
`docker compose up -d --build --wait` after the tests.

To test diarization on a recording of your own, copy the example and describe the recording in the copy, which is
ignored by Git:

```bash
cp tests/recording.example.json tests/recording.local.json
scripts/test.sh -m recording
```

## Licences

The files in this repository are [MIT licensed](LICENSE). What the image is built from has its own licences:

[tinyasr-service](https://github.com/ahmetoner/tinyasr-service) is MIT licensed.
[TinyASR](https://github.com/dkaraush/tinyasr) and its [models](https://huggingface.co/TelegramMessenger/TinyASR) are
licensed under Apache-2.0. The image also includes third-party components under their own licences, among them FFmpeg
libraries (LGPL v3).

The [Brazilian Portuguese model](#brazilian-portuguese) in the image has weights derived from TinyASR's, modified by
further training, and is licensed under Apache-2.0 like them. It was trained on data under CC0, CC BY and MIT:
YODAS-Granary, Common Voice 22, FLEURS, CETUC, LapsBM, Multilingual LibriSpeech, CML-TTS, and the Brazilian Federal
Constitution and Consumer Protection Code. Its ONNX conversion was made with the exporter of
[onnx-asr](https://github.com/istupakov/onnx-asr), which is MIT licensed.

Diarization adds:

- [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp): Apache-2.0.
- The [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) model: OpenMDW-1.1.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): Apache-2.0.
- The pyannote segmentation 3.0 model: MIT.
- The WeSpeaker ResNet34-LM speaker embedding model: CC-BY-4.0. Attribution:
  [WeSpeaker](https://github.com/wenet-e2e/wespeaker), trained on VoxCeleb.

The image for `gpu` also includes:

- [ONNX Runtime](https://github.com/microsoft/onnxruntime): MIT.
- [onnx-asr](https://github.com/istupakov/onnx-asr): MIT.
- NVIDIA CUDA libraries, under NVIDIA's own licence terms. The texts are in `/opt/cuda/licenses` in the image, and those
  that come with NeMo-Speech.cpp in `/opt/nemo/share/licenses`.

The other [ONNX speech models](https://huggingface.co/istupakov/tinyasr-onnx) are not part of the image: they are
downloaded at run time. Their model card states GPL-3.0.
