from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse

from ..auth import require_api_key
from ..config import get_settings
from ..deps import get_transcription_service
from ..model_managers.vad_manager import VadOptions
from ..services.response_formatters import as_json, as_srt, as_text, as_verbose_json, as_vtt
from ..services.transcription import TranscriptionService

router = APIRouter(prefix="/v1/audio", tags=["audio"])
logger = logging.getLogger(__name__)

_RESPONSE_FORMATTERS = {
    "json": (as_json, JSONResponse),
    "text": (as_text, PlainTextResponse),
    "srt": (as_srt, PlainTextResponse),
    "vtt": (as_vtt, PlainTextResponse),
    "verbose_json": (as_verbose_json, JSONResponse),
    "diarized_json": (as_verbose_json, JSONResponse),
}
SUPPORTED_RESPONSE_FORMATS = set(_RESPONSE_FORMATTERS)
SUPPORTED_TIMESTAMP_GRANULARITIES = {"word", "segment"}


def _friendly_runtime_error_detail(exc: RuntimeError) -> str:
    detail = str(exc).strip()
    lowered = detail.lower()

    if "out of memory" in lowered:
        return (
            f"{detail} "
            "Hint: GPU memory is too tight for this request. Try `diarize=false`, shorter audio, "
            "or set `PARAKEET__DEVICE_CUDA=cpu` (and optionally `DIARIZATION__DEVICE_CUDA=cpu`)."
        )

    if "device not ready" in lowered:
        return (
            f"{detail} "
            "Hint: the GPU stopped responding during inference. Try a smaller "
            "`PARAKEET__CUDA_CHUNK_SECONDS_OVERRIDE` such as `120`, or lower "
            "`PARAKEET__CUDA_CHUNK_MAX_SECONDS`."
        )

    if (
        "invalid ptx" in lowered
        or "cuda error: invalid argument" in lowered
        or "no kernel image is available" in lowered
    ):
        return (
            f"{detail} "
            "Hint: this GPU/runtime combo is incompatible with the current CUDA path. "
            "On Maxwell/TITAN-era GPUs, set `PARAKEET__CUDA_FORCE_GREEDY_DECODING=true` "
            "to avoid NeMo's batched CUDA graph decoder. "
            "On RTX 50-series / Blackwell GPUs, rebuild or pull an image with PyTorch CUDA 12.8+ wheels. "
            "Set `PARAKEET__DEVICE_CUDA=cpu` (and optionally `DIARIZATION__DEVICE_CUDA=cpu`) "
            "to run reliably on this host."
        )

    return detail


@router.post("/transcriptions", dependencies=[Depends(require_api_key)])
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    timestamp_granularities: Annotated[
        list[str] | None,
        Form(alias="timestamp_granularities[]"),
    ] = None,
    timestamp_granularities_plain: str | None = Form(default=None, alias="timestamp_granularities"),
    stream: bool = Form(default=False),
    diarize: bool = Form(default=False),
    speaker_embeddings: bool = Form(default=False),
    highlight_words: bool = Form(default=False),
    prompt: str | None = Form(default=None),
    temperature: float | None = Form(default=None),
    hotwords: str | None = Form(default=None),
    forced_alignment: bool = Form(default=False),
    vad_filter: bool | None = Form(default=None),
    vad_method: str | None = Form(default=None),
    vad_onset: float | None = Form(default=None),
    vad_offset: float | None = Form(default=None),
    chunk_size: float | None = Form(default=None),
    min_speech_duration_ms: int | None = Form(default=None),
    min_silence_duration_ms: int | None = Form(default=None),
    speech_pad_ms: int | None = Form(default=None),
    service: TranscriptionService = Depends(get_transcription_service),
):
    route_started = time.perf_counter()
    _ = highlight_words

    resolved_model = getattr(service, "configured_model_name", None) or "nvidia/parakeet-tdt-0.6b-v2"
    if model and model != resolved_model:
        logger.info(
            "Ignoring client-provided model '%s'; using configured model '%s'.",
            model,
            resolved_model,
        )

    if stream:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Streaming responses are not supported.",
        )

    if language and language.lower() not in {"en", "english"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only English transcription is supported.",
        )

    if response_format not in SUPPORTED_RESPONSE_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported response_format '{response_format}'.",
        )

    timestamps = list(timestamp_granularities or [])
    if timestamp_granularities_plain:
        plain = timestamp_granularities_plain.strip()
        parsed: list[str] = []
        if plain.startswith("["):
            try:
                loaded = json.loads(plain)
                if isinstance(loaded, list):
                    parsed = [str(item).strip() for item in loaded]
            except json.JSONDecodeError:
                parsed = []
        if not parsed:
            parsed = [item.strip() for item in plain.split(",") if item.strip()]
        timestamps.extend(parsed)

    if not timestamps:
        form = await request.form()
        parsed: list[str] = []
        for key, value in form.multi_items():
            if not key.startswith("timestamp_granularities"):
                continue
            if isinstance(value, str):
                parsed.append(value.strip())
        timestamps = [value for value in parsed if value]

    if any(granularity not in SUPPORTED_TIMESTAMP_GRANULARITIES for granularity in timestamps):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unsupported timestamp_granularities[] value.",
        )

    settings = get_settings()
    if settings.debug_log_transcription_payload:
        logger.warning(
            "Incoming /v1/audio/transcriptions payload: %s",
            {
                "filename": file.filename,
                "content_type": file.content_type,
                "size_bytes": getattr(file, "size", None),
                "model_requested": model,
                "model_used": resolved_model,
                "language": language,
                "response_format": response_format,
                "timestamp_granularities": timestamps,
                "stream": stream,
                "diarize": diarize,
                "speaker_embeddings": speaker_embeddings,
                "highlight_words": highlight_words,
                "prompt_present": bool(prompt),
                "temperature": temperature,
                "hotwords_present": bool(hotwords),
                "forced_alignment": forced_alignment,
                "vad_filter": vad_filter,
                "vad_method": vad_method,
                "vad_onset": vad_onset,
                "vad_offset": vad_offset,
                "chunk_size": chunk_size,
                "min_speech_duration_ms": min_speech_duration_ms,
                "min_silence_duration_ms": min_silence_duration_ms,
                "speech_pad_ms": speech_pad_ms,
            },
        )

    if prompt:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Prompt biasing is not supported.",
        )

    if temperature not in (None, 0, 0.0):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Temperature sampling is not supported.",
        )

    if hotwords:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Hotwords are not supported.",
        )

    try:
        vad_options = VadOptions.from_settings(
            settings.vad,
            enabled=vad_filter,
            method=vad_method,
            vad_onset=vad_onset,
            vad_offset=vad_offset,
            chunk_size=chunk_size,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )
        vad_options.validate()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    try:
        stage_started = time.perf_counter()
        payload = await service.transcribe_upload(
            upload=file,
            language=language,
            diarize=diarize,
            vad_options=vad_options,
            forced_alignment=settings.forced_alignment.enabled or forced_alignment,
            **({"speaker_embeddings": True} if diarize and speaker_embeddings else {}),
        )
        _emit_route_timing("route_service", stage_started, route_started=route_started)
    except ValueError as exc:
        logger.warning("Transcription rejected: %s", exc)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Transcription runtime error")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=_friendly_runtime_error_detail(exc),
        ) from exc

    payload["model"] = resolved_model

    stage_started = time.perf_counter()
    formatter, response_cls = _RESPONSE_FORMATTERS[response_format]
    # Formatting is O(words x segments) on long audio; keep it off the event loop.
    content = await asyncio.to_thread(formatter, payload)
    if response_cls is PlainTextResponse:
        response = PlainTextResponse(content, media_type="text/plain; charset=utf-8")
    else:
        response = JSONResponse(content)

    _emit_route_timing(
        "route_response_format",
        stage_started,
        route_started=route_started,
        extra=f"format={response_format}",
    )
    _emit_route_timing("route_total", route_started, route_started=route_started)
    return response


@router.post("/diarization", dependencies=[Depends(require_api_key)])
async def create_diarization(
    file: UploadFile = File(...),
    service: TranscriptionService = Depends(get_transcription_service),
):
    """Speaker turns and per-speaker voice embeddings, without transcription."""
    route_started = time.perf_counter()
    try:
        payload = await service.diarize_upload(upload=file)
    except ValueError as exc:
        logger.warning("Diarization rejected: %s", exc)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Diarization runtime error")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=_friendly_runtime_error_detail(exc),
        ) from exc
    _emit_route_timing("route_total", route_started, route_started=route_started)
    return JSONResponse(payload)


def _emit_route_timing(
    stage: str,
    started_at: float,
    *,
    route_started: float,
    extra: str | None = None,
) -> None:
    elapsed = time.perf_counter() - started_at
    total = time.perf_counter() - route_started
    suffix = f" {extra}" if extra else ""
    print(
        f"Transcription timing: stage={stage} elapsed={elapsed:.2f}s total={total:.2f}s{suffix}",
        file=sys.stderr,
        flush=True,
    )
