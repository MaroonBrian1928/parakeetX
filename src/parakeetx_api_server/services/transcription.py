from __future__ import annotations

import asyncio
import copy
import hashlib
import resource
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from ..model_managers.diarization_manager import DiarizationModelManager
from ..model_managers.forced_alignment_manager import ForcedAlignmentModelManager, merge_aligned_words
from ..model_managers.parakeet_manager import ParakeetModelManager
from ..model_managers.vad_manager import VadModelManager, VadOptions
from ..memory import release_memory_to_os
from .audio import normalize_audio_to_wav
from .speaker_assignment import assign_speakers


@dataclass(frozen=True)
class _TranscriptionRequestKey:
    audio_sha256: str
    language: str | None
    diarize: bool
    vad_options: VadOptions
    forced_alignment: bool
    speaker_embeddings: bool


class TranscriptionService:
    _UPLOAD_CHUNK_BYTES = 1024 * 1024

    def __init__(
        self,
        *,
        parakeet_manager: ParakeetModelManager,
        diarization_manager: DiarizationModelManager,
        vad_manager: VadModelManager,
        forced_alignment_manager: ForcedAlignmentModelManager,
        max_concurrency: int,
        unload_asr_before_diarization: bool = False,
        unload_asr_before_forced_alignment: bool = False,
        empty_cuda_cache_after_stage: bool = False,
    ) -> None:
        self._parakeet_manager = parakeet_manager
        self._diarization_manager = diarization_manager
        self._vad_manager = vad_manager
        self._forced_alignment_manager = forced_alignment_manager
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._unload_asr_before_diarization = unload_asr_before_diarization
        self._unload_asr_before_forced_alignment = unload_asr_before_forced_alignment
        self._empty_cuda_cache_after_stage = empty_cuda_cache_after_stage
        self._inflight_lock = asyncio.Lock()
        self._inflight: dict[_TranscriptionRequestKey, asyncio.Task[dict[str, Any]]] = {}
        self._background_tasks: set[asyncio.Task[dict[str, Any]]] = set()

    def _memory_note(self) -> str:
        """Memory snapshot for stage timing lines; VRAM peak is reset so each note covers one stage.

        Diagnostics only: any failure yields a partial note rather than failing the request.
        """
        rss_peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        parts = [f"rss_peak_gib={rss_peak_gib:.2f}"]
        try:
            resident = [
                name
                for name, manager in (
                    ("asr", self._parakeet_manager),
                    ("fa", self._forced_alignment_manager),
                    ("diar", self._diarization_manager),
                )
                if manager.status()["loaded"]
            ]
            parts.insert(0, f"resident={','.join(resident) or 'none'}")
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info()
                parts += [
                    f"vram_alloc_gib={torch.cuda.memory_allocated() / 1024**3:.2f}",
                    f"vram_peak_gib={torch.cuda.max_memory_allocated() / 1024**3:.2f}",
                    f"vram_free_gib={free_bytes / 1024**3:.2f}",
                ]
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        return " ".join(parts)

    @property
    def configured_model_name(self) -> str:
        return self._parakeet_manager.configured_model_name

    async def _attach_or_start_inflight(
        self,
        *,
        key: _TranscriptionRequestKey,
        source_path: Path,
        normalized_path: Path,
        request_started: float,
        audio_hash_prefix: str,
    ) -> dict[str, Any]:
        task: asyncio.Task[dict[str, Any]]
        owner = False
        wait_started = time.perf_counter()

        async with self._inflight_lock:
            existing = self._inflight.get(key)
            if existing is not None and existing.done():
                self._inflight.pop(key, None)
                existing = None

            if existing is None:
                task = asyncio.create_task(
                    self._transcribe_source(
                        source_path=source_path,
                        normalized_path=normalized_path,
                        language=key.language,
                        diarize=key.diarize,
                        vad_options=key.vad_options,
                        forced_alignment=key.forced_alignment,
                        speaker_embeddings=key.speaker_embeddings,
                        request_started=request_started,
                    )
                )
                self._inflight[key] = task
                owner = True
            else:
                task = existing

        if not owner:
            result = await asyncio.shield(task)
            _emit_stage_timing(
                "dedupe_wait",
                wait_started,
                request_started=request_started,
                extra=f"attached=true sha256={audio_hash_prefix}",
            )
            return copy.deepcopy(result)

        try:
            result = await task
            return copy.deepcopy(result)
        finally:
            async with self._inflight_lock:
                if self._inflight.get(key) is task:
                    self._inflight.pop(key, None)

    async def transcribe_upload(
        self,
        *,
        upload: UploadFile,
        language: str | None,
        diarize: bool,
        vad_options: VadOptions,
        forced_alignment: bool,
        speaker_embeddings: bool = False,
    ) -> dict[str, Any]:
        request_started = time.perf_counter()
        suffix = Path(upload.filename or "upload.wav").suffix or ".wav"

        try:
            with tempfile.TemporaryDirectory(prefix="parakeetx-") as tmpdir:
                tmpdir_path = Path(tmpdir)
                source_path = tmpdir_path / f"input{suffix}"
                normalized_path = tmpdir_path / "normalized.wav"

                stage_started = time.perf_counter()
                hasher = hashlib.sha256()
                bytes_written = 0
                with source_path.open("wb") as source_file:
                    while chunk := await upload.read(self._UPLOAD_CHUNK_BYTES):
                        source_file.write(chunk)
                        hasher.update(chunk)
                        bytes_written += len(chunk)
                audio_sha256 = hasher.hexdigest()
                audio_hash_prefix = audio_sha256[:12]
                _emit_stage_timing(
                    "upload_read_write",
                    stage_started,
                    request_started=request_started,
                    extra=f"bytes={bytes_written} sha256={audio_hash_prefix}",
                )

                key = _TranscriptionRequestKey(
                    audio_sha256=audio_sha256,
                    language=language,
                    diarize=diarize,
                    vad_options=vad_options,
                    forced_alignment=forced_alignment,
                    speaker_embeddings=diarize and speaker_embeddings,
                )
                return await self._attach_or_start_inflight(
                    key=key,
                    source_path=source_path,
                    normalized_path=normalized_path,
                    request_started=request_started,
                    audio_hash_prefix=audio_hash_prefix,
                )
        finally:
            release_memory_to_os(clear_cuda=True)

    async def diarize_upload(self, *, upload: UploadFile) -> dict[str, Any]:
        """Diarize an upload and return per-speaker embeddings, without ASR.

        For clients that already have a transcript and only need speaker
        turns and voice embeddings, such as voiceprint backfills. Shares the
        concurrency slot with transcription so the two never contend for GPU
        memory.
        """
        request_started = time.perf_counter()
        suffix = Path(upload.filename or "upload.wav").suffix or ".wav"
        tmpdir_path = Path(tempfile.mkdtemp(prefix="parakeetx-diar-"))
        try:
            source_path = tmpdir_path / f"input{suffix}"
            stage_started = time.perf_counter()
            bytes_written = 0
            with source_path.open("wb") as source_file:
                while chunk := await upload.read(self._UPLOAD_CHUNK_BYTES):
                    source_file.write(chunk)
                    bytes_written += len(chunk)
            _emit_stage_timing(
                "upload_read_write",
                stage_started,
                request_started=request_started,
                extra=f"bytes={bytes_written}",
            )
        except BaseException:
            shutil.rmtree(tmpdir_path, ignore_errors=True)
            raise

        # The diarization thread and speakrs subprocess can't be interrupted, so
        # the work runs in its own task that keeps the concurrency slot and the
        # temp files until it really finishes, even if the client disconnects.
        task = asyncio.create_task(
            self._diarize_file(
                tmpdir_path=tmpdir_path,
                source_path=source_path,
                request_started=request_started,
            )
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return await asyncio.shield(task)

    async def _diarize_file(
        self, *, tmpdir_path: Path, source_path: Path, request_started: float
    ) -> dict[str, Any]:
        normalized_path = tmpdir_path / "normalized.wav"
        try:
            wait_started = time.perf_counter()
            async with self._semaphore:
                _emit_stage_timing(
                    "slot_wait",
                    wait_started,
                    request_started=request_started,
                    extra="acquired=true",
                )
                stage_started = time.perf_counter()
                await asyncio.to_thread(normalize_audio_to_wav, source_path, normalized_path)
                _emit_stage_timing(
                    "audio_normalize", stage_started, request_started=request_started
                )

                if self._unload_asr_before_diarization:
                    stage_started = time.perf_counter()
                    await asyncio.to_thread(self._parakeet_manager.unload_model)
                    _emit_stage_timing(
                        "asr_unload_before_diarization",
                        stage_started,
                        request_started=request_started,
                    )

                stage_started = time.perf_counter()
                segments, embeddings = await asyncio.to_thread(
                    self._diarization_manager.diarize,
                    normalized_path,
                    return_embeddings=True,
                )
                _emit_stage_timing(
                    "diarization",
                    stage_started,
                    request_started=request_started,
                    extra=f"segments={len(segments)} {self._memory_note()}",
                )
                duration = await asyncio.to_thread(_audio_duration_seconds, normalized_path)

            labels = {str(item["speaker"]) for item in segments}
            _emit_stage_timing("total", request_started, request_started=request_started)
            return {
                "duration": duration,
                "diarization": segments,
                "speaker_embeddings": {
                    label: vector for label, vector in embeddings.items() if label in labels
                },
                "speaker_embedding_model": self._diarization_manager.embedding_model,
            }
        finally:
            shutil.rmtree(tmpdir_path, ignore_errors=True)
            release_memory_to_os(clear_cuda=True)

    async def _transcribe_source(
        self,
        *,
        source_path: Path,
        normalized_path: Path,
        language: str | None,
        diarize: bool,
        vad_options: VadOptions,
        forced_alignment: bool,
        speaker_embeddings: bool,
        request_started: float,
    ) -> dict[str, Any]:
        wait_started = time.perf_counter()
        async with self._semaphore:
            _emit_stage_timing(
                "slot_wait",
                wait_started,
                request_started=request_started,
                extra="acquired=true",
            )

            stage_started = time.perf_counter()
            await asyncio.to_thread(normalize_audio_to_wav, source_path, normalized_path)
            _emit_stage_timing(
                "audio_normalize",
                stage_started,
                request_started=request_started,
            )

            vad_segments: list[dict[str, Any]] = []
            if vad_options.enabled:
                stage_started = time.perf_counter()
                vad_segments = await asyncio.to_thread(
                    self._vad_manager.detect,
                    normalized_path,
                    vad_options,
                )
                _emit_stage_timing(
                    "vad",
                    stage_started,
                    request_started=request_started,
                    extra=f"segments={len(vad_segments)}",
                )

            stage_started = time.perf_counter()
            if vad_options.enabled:
                asr_payload = await asyncio.to_thread(
                    self._parakeet_manager.transcribe_regions,
                    normalized_path,
                    vad_segments,
                    language=language,
                )
            else:
                asr_payload = await asyncio.to_thread(
                    self._parakeet_manager.transcribe,
                    normalized_path,
                    language=language,
                )
            _emit_stage_timing(
                "asr",
                stage_started,
                request_started=request_started,
                extra=(
                    f"words={len(asr_payload.get('words', []))} "
                    f"segments={len(asr_payload.get('segments', []))} "
                    f"{self._memory_note()}"
                ),
            )
            if self._empty_cuda_cache_after_stage:
                release_memory_to_os(clear_cuda=True)

            if forced_alignment and self._forced_alignment_manager.settings.method == "qwen":
                if self._unload_asr_before_forced_alignment:
                    stage_started = time.perf_counter()
                    await asyncio.to_thread(self._parakeet_manager.unload_model)
                    _emit_stage_timing(
                        "asr_unload_before_forced_alignment",
                        stage_started,
                        request_started=request_started,
                    )

                stage_started = time.perf_counter()
                aligned_words = await asyncio.to_thread(
                    self._forced_alignment_manager.align_segments,
                    normalized_path,
                    segments=list(asr_payload.get("segments", [])),
                    language=language or asr_payload.get("language"),
                )
                fallback_words = 0
                if aligned_words:
                    asr_payload["words"], fallback_words = merge_aligned_words(
                        list(asr_payload.get("words", [])),
                        aligned_words,
                        list(asr_payload.get("segments", [])),
                    )
                _emit_stage_timing(
                    "forced_alignment",
                    stage_started,
                    request_started=request_started,
                    extra=(
                        f"method=qwen words={len(asr_payload.get('words', []))} "
                        f"native_fallback_words={fallback_words} "
                        f"{self._memory_note()}"
                    ),
                )
                if self._empty_cuda_cache_after_stage:
                    release_memory_to_os(clear_cuda=True)
            elif forced_alignment:
                _emit_stage_timing(
                    "forced_alignment",
                    time.perf_counter(),
                    request_started=request_started,
                    extra=("method=parakeet " f"words={len(asr_payload.get('words', []))}"),
                )

            diarization_segments: list[dict[str, Any]] = []
            embedding_vectors: dict[str, list[float]] = {}
            if diarize:
                if self._unload_asr_before_diarization:
                    stage_started = time.perf_counter()
                    await asyncio.to_thread(self._parakeet_manager.unload_model)
                    _emit_stage_timing(
                        "asr_unload_before_diarization",
                        stage_started,
                        request_started=request_started,
                    )

                stage_started = time.perf_counter()
                if vad_options.enabled:
                    diarization_segments = await asyncio.to_thread(
                        self._diarization_manager.diarize_regions,
                        normalized_path,
                        vad_segments,
                        **({"return_embeddings": True} if speaker_embeddings else {}),
                    )
                else:
                    diarization_segments = await asyncio.to_thread(
                        self._diarization_manager.diarize,
                        normalized_path,
                        **({"return_embeddings": True} if speaker_embeddings else {}),
                    )
                if speaker_embeddings:
                    diarization_segments, embedding_vectors = diarization_segments
                _emit_stage_timing(
                    "diarization",
                    stage_started,
                    request_started=request_started,
                    extra=(
                        f"segments={len(diarization_segments)} "
                        f"vad_compacted={str(vad_options.enabled).lower()} "
                        f"{self._memory_note()}"
                    ),
                )
                if self._empty_cuda_cache_after_stage:
                    release_memory_to_os(clear_cuda=True)

            stage_started = time.perf_counter()
            words, segments = await asyncio.to_thread(
                assign_speakers,
                list(asr_payload.get("words", [])),
                list(asr_payload.get("segments", [])),
                diarization_segments,
            )
            _emit_stage_timing(
                "speaker_assignment",
                stage_started,
                request_started=request_started,
                extra=f"words={len(words)} segments={len(segments)}",
            )

            _emit_stage_timing("total", request_started, request_started=request_started)
            result = {
                "text": asr_payload.get("text", ""),
                "language": asr_payload.get("language", "en"),
                "model": asr_payload.get("model"),
                "words": words,
                "segments": segments,
                "diarization": diarization_segments,
                "vad": vad_segments,
            }
            if speaker_embeddings:
                labels = {str(item["speaker"]) for item in diarization_segments}
                result["speaker_embeddings"] = {label: vector for label, vector in embedding_vectors.items() if label in labels}
                result["speaker_embedding_model"] = self._diarization_manager.embedding_model
            return result


def _emit_stage_timing(
    stage: str,
    started_at: float,
    *,
    request_started: float,
    extra: str | None = None,
) -> None:
    elapsed = time.perf_counter() - started_at
    total = time.perf_counter() - request_started
    suffix = f" {extra}" if extra else ""
    print(
        f"Transcription timing: stage={stage} elapsed={elapsed:.2f}s total={total:.2f}s{suffix}",
        file=sys.stderr,
        flush=True,
    )


def _audio_duration_seconds(path: Path) -> float:
    import soundfile as sf

    return float(sf.info(str(path)).duration)
