"""
Adds diarization to upstream's two transcription endpoints. Each is replaced by one with the same parameters plus the
new ones, which calls upstream's handler unchanged unless diarization is requested.
"""

import inspect
import json
import logging
import time
from collections.abc import Callable
from typing import Annotated, Literal
from urllib.parse import quote

from app import openai_api, service, webservice
from app.results import format_result, verbose_json
from fastapi import APIRouter, Depends, FastAPI, Form, HTTPException, Query, Security
from fastapi.responses import Response, StreamingResponse
from fastapi.routing import APIRoute
from tinyasr_kit import SAMPLE_RATE, UnsupportedLanguageError

from tinyasr_diarize.config import Config, load
from tinyasr_diarize.engine import DiarizationError, DiarizationTimeout, Diarizer
from tinyasr_diarize.merge import letter_label, split_by_speaker, whisper_label

logger = logging.getLogger(__name__)

DISABLED = "Speaker diarization is disabled on this server"
TOO_FEW = "min_speakers must not be greater than max_speakers"


def _diarize(
    diarizer: Diarizer, audio, filename: str, code: str | None, prompt: str | None,
    keywords: list[str], candidates: list[str], min_speakers: int | None, max_speakers: int | None,
) -> tuple[dict, list[dict]]:  # fmt: skip
    """Returns upstream's transcription and its segments split by speaker."""
    start = time.time()
    result = service.asr_model.transcribe(audio, code, prompt, keywords, candidates)
    turns = []
    if any(segment["words"] for segment in result["segments"]):
        turns = diarizer.diarize(audio, min_speakers, max_speakers)
    segments = split_by_speaker(result["segments"], turns)
    logger.info(
        "Diarized %r (%.1fs of audio, language %s, %d speakers) in %.1fs",
        filename, result["duration"], result["language"], len({s["speaker"] for s in segments}), time.time() - start,
    )  # fmt: skip
    return result, segments


def _openai_segments(segments: list[dict]) -> list[dict]:
    return [
        {
            "type": "transcript.text.segment",
            "id": f"seg_{number:03d}",
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"].strip(),
            "speaker": letter_label(segment["speaker"]),
        }
        for number, segment in enumerate(segments, start=1)
    ]


def diarized_output(result: dict, segments: list[dict], output: str, words: bool = False) -> str:
    """The /asr formats with speakers. Subtitles are rendered by upstream, one segment at a time."""
    if output == "json":
        segments = [
            {**segment, "words": [{**w, "speaker": whisper_label(w["speaker"])} for w in segment["words"]]}
            for segment in segments
        ]
        data = verbose_json({**result, "segments": segments}, words=words)
        for item, segment in zip(data["segments"], segments, strict=True):
            item["speaker"] = whisper_label(segment["speaker"])
        return json.dumps(data, ensure_ascii=False)
    if output == "txt":
        lines = [f"[{whisper_label(s['speaker'])}]: {s['text'].strip()}\n" for s in segments]
        return "".join(lines) or "\n"

    header = format_result({**result, "segments": []}, output)
    parts = [header]
    cues = 0
    for segment in segments:
        prefix = f"[{whisper_label(segment['speaker'])}]: "
        body = format_result({**result, "segments": [segment]}, output).removeprefix(header)
        if output == "tsv":
            start, end, text = body.split("\t", 2)
            parts.append(f"{start}\t{end}\t{prefix}{text}")
            continue
        blocks = body.removesuffix("\n\n").split("\n\n")
        for block in blocks:
            lines = block.split("\n")
            if output == "srt":
                cues += 1
                lines[0] = str(cues)
            text = 2 if output == "srt" else 1
            lines[text] = prefix + lines[text]
            parts.append("\n".join(lines) + "\n\n")
    return "".join(parts)


def _extend(upstream: Callable, handler: Callable, replaced: dict, added: dict) -> Callable:
    """Gives handler the signature of upstream, with some annotations replaced and parameters added, for FastAPI."""
    signature = inspect.signature(upstream)
    parameters = [
        parameter.replace(annotation=replaced[name]) if name in replaced else parameter
        for name, parameter in signature.parameters.items()
    ]
    parameters += [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=annotation)
        for name, (annotation, default) in added.items()
    ]
    handler.__signature__ = signature.replace(parameters=parameters)
    return handler


def _transcriptions_handler(diarizer: Diarizer, enabled: bool) -> Callable:
    upstream = openai_api.create_transcription
    upstream_formats = inspect.signature(upstream).parameters["response_format"].annotation.__origin__

    def handler(**params):
        min_speakers, max_speakers = params.pop("min_speakers"), params.pop("max_speakers")
        if params["response_format"] != "diarized_json":
            return upstream(**params)
        if not enabled:
            raise openai_api.openai_error(400, DISABLED, param="response_format", code="diarization_disabled")
        if min_speakers and max_speakers and min_speakers > max_speakers:
            raise openai_api.openai_error(400, TOO_FEW, param="min_speakers")
        language, file = params["language"], params["file"]
        code = openai_api._language_code(language) if language else None
        candidates = [openai_api._language_code(item) for item in params["languages"] or []]
        audio = service.read_audio(file)
        usage = openai_api._usage(len(audio) / SAMPLE_RATE)
        try:
            result, segments = _diarize(
                diarizer, audio, file.filename, code, params["prompt"], params["keywords"] or [], candidates,
                min_speakers, max_speakers,
            )  # fmt: skip
        except DiarizationTimeout as e:
            raise openai_api.openai_error(504, str(e), code="diarization_timeout") from e
        except DiarizationError as e:
            raise openai_api.openai_error(500, str(e), code="diarization_failed") from e
        if params["stream"]:
            events = _openai_segments(segments)
            events.append({"type": "transcript.text.done", "text": result["text"], "usage": usage})
            return StreamingResponse(map(openai_api._sse, events), media_type="text/event-stream")
        return {
            "task": "transcribe",
            "duration": result["duration"],
            "text": result["text"],
            "segments": _openai_segments(segments),
            "usage": usage,
        }

    formats = Literal[(*upstream_formats.__args__, "diarized_json")]
    speakers = Annotated[int | None, Form(ge=1, description="Only used with response_format=diarized_json")]
    return _extend(
        upstream,
        handler,
        replaced={"response_format": Annotated[formats, Form()]},
        added={"min_speakers": (speakers, None), "max_speakers": (speakers, None)},
    )


def _asr_handler(diarizer: Diarizer, enabled: bool) -> Callable:
    upstream = webservice.asr

    def handler(**params):
        diarize = params.pop("diarize")
        min_speakers, max_speakers = params.pop("min_speakers"), params.pop("max_speakers")
        if not diarize:
            return upstream(**params)
        if not enabled:
            raise HTTPException(status_code=422, detail=DISABLED)
        if min_speakers and max_speakers and min_speakers > max_speakers:
            raise HTTPException(status_code=422, detail=TOO_FEW)
        language, audio_file, output = params["language"], params["audio_file"], params["output"]
        try:
            code = service.asr_model.find_language(language) if language else None
        except UnsupportedLanguageError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        audio = service.read_audio(audio_file, params["encode"])
        try:
            result, segments = _diarize(
                diarizer, audio, audio_file.filename, code, params["initial_prompt"], [], [],
                min_speakers, max_speakers,
            )  # fmt: skip
        except DiarizationTimeout as e:
            raise HTTPException(status_code=504, detail=str(e)) from e
        except DiarizationError as e:
            raise HTTPException(status_code=500, detail=str(e)) from e
        content = diarized_output(result, segments, output, params["word_timestamps"])
        headers = {
            "Asr-Engine": "tinyasr",
            "Content-Disposition": f'attachment; filename="{quote(audio_file.filename)}.{output}"',
        }
        return Response(content, media_type=webservice.MEDIA_TYPES[output], headers=headers)

    speakers = Annotated[int | None, Query(ge=1, description="Only used with diarize=true")]
    return _extend(
        upstream,
        handler,
        replaced={},
        added={
            "diarize": (Annotated[bool, Query(description="Label the speakers as SPEAKER_00, ...")], False),
            "min_speakers": (speakers, None),
            "max_speakers": (speakers, None),
        },
    )


def _replace(router: APIRouter, path: str, endpoint: Callable, **options):
    """Removes the router's POST route for the path, so that the schema lists ours only, and adds ours."""
    [route] = [r for r in router.routes if isinstance(r, APIRoute) and r.path == path and "POST" in r.methods]
    router.routes.remove(route)
    router.add_api_route(path.removeprefix(router.prefix), endpoint, methods=["POST"], name=route.name, **options)


def install(app: FastAPI, config: Config | None = None, diarizer: Diarizer | None = None):
    config = config or load()
    diarizer = diarizer or Diarizer(config)
    limit = Depends(service.limit_pending_requests)
    _replace(
        openai_api.router,
        "/v1/audio/transcriptions",
        _transcriptions_handler(diarizer, config.enabled),
        tags=["Audio"],
        dependencies=[limit],
    )
    _replace(
        app.router,
        "/asr",
        _asr_handler(diarizer, config.enabled),
        tags=["ASR"],
        dependencies=[Security(service.verify_api_key), limit],
    )
    app.openapi_schema = None
    logger.info(
        "Diarization %s: %d threads, threshold %g, %d at once, timeout %gs",
        "enabled" if config.enabled else "disabled",
        config.threads, config.threshold, config.concurrency, config.timeout,
    )  # fmt: skip
