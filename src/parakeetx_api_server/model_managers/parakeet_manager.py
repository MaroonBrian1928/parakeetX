from __future__ import annotations

import logging
import math
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..config import ParakeetSettings
from ..log_filters import install_noisy_dependency_log_filters, suppress_noisy_dependency_streams
from ..memory import release_memory_to_os
from .device_capability import (
    MIN_CUDA_GRAPH_DECODER_CAPABILITY,
    MIN_FP16_CAPABILITY,
    MIN_TORCH_COMPILE_CAPABILITY,
    cuda_compute_capability,
    meets_capability,
)
from .idle_eviction import IdleModelEvictor
from .model_worker import ModelWorkerClient

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class ParakeetModelManager:
    def __init__(
        self,
        settings: ParakeetSettings,
        *,
        idle_evict_minutes: float | None = None,
        worker_client: ModelWorkerClient | None = None,
    ) -> None:
        self._settings = settings
        self._model: Any | None = None
        self._half_precision_active = False
        self._worker_client = worker_client
        self._worker_loaded = False
        self._lock = threading.Lock()
        self._idle_evictor = IdleModelEvictor(
            model_label="parakeet",
            idle_minutes=idle_evict_minutes,
            is_loaded=self._is_loaded,
            unload=self.unload_model,
        )

    @property
    def configured_model_name(self) -> str:
        return self._settings.model_name

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._is_loaded(),
            "model_name": self._settings.model_name,
            "device": self._settings.device,
            "idle_evict_minutes": self._idle_evictor.idle_minutes,
        }

    def load_model(self) -> dict[str, Any]:
        if self._worker_client is not None:
            status = self._worker_client.load_parakeet()
            self._worker_loaded = True
            self._idle_evictor.note_loaded()
            status["idle_evict_minutes"] = self._idle_evictor.idle_minutes
            return status

        with self._lock:
            if self._model is not None:
                return self.status()

            load_started = time.perf_counter()
            install_noisy_dependency_log_filters()
            try:
                with suppress_noisy_dependency_streams():
                    from nemo.collections.asr.models import ASRModel
                    from nemo.core.connectors.save_restore_connector import SaveRestoreConnector
            except ImportError as exc:
                raise RuntimeError(
                    "NeMo ASR dependencies are not installed. Install with `uv sync --extra nemo`."
                ) from exc

            save_restore_connector = _build_save_restore_connector(
                SaveRestoreConnector,
                torch_load_mmap=self._settings.torch_load_mmap,
                use_safetensors=self._settings.use_safetensors_fast_load,
                target_device=self._settings.device,
            )
            if self._settings.use_extracted_nemo_cache:
                with suppress_noisy_dependency_streams():
                    model_file = ASRModel.from_pretrained(
                        self._settings.model_name,
                        return_model_file=True,
                    )
                extracted_dir = _ensure_extracted_nemo_cache(
                    Path(model_file),
                    SaveRestoreConnector=SaveRestoreConnector,
                )
                save_restore_connector.model_extracted_dir = str(extracted_dir)

            with suppress_noisy_dependency_streams():
                self._model = ASRModel.from_pretrained(
                    self._settings.model_name,
                    map_location=self._settings.device,
                    save_restore_connector=save_restore_connector,
                )
            self._configure_cuda_runtime(self._model)
            self._configure_decoding(self._model)
            # NeMo leaves a second copy of the weights on the device until the next GC (~2.3 GiB
            # for parakeet-tdt-0.6b), and half() leaves the fp32 weights in the CUDA cache.
            release_memory_to_os(clear_cuda=self._settings.device.startswith("cuda"))
            print(f"Model load: parakeet elapsed={time.perf_counter() - load_started:.2f}s", file=sys.stderr, flush=True)

        self._idle_evictor.note_loaded()
        return self.status()

    def _configure_cuda_runtime(self, model: Any) -> None:
        if not self._settings.device.startswith("cuda"):
            return

        try:
            import torch

            device = torch.device(self._settings.device)
            if hasattr(model, "to"):
                model.to(device)

            if self._settings.cuda_half_precision and hasattr(model, "half"):
                if meets_capability(self._settings.device, MIN_FP16_CAPABILITY):
                    model.half()
                    self._half_precision_active = True
                    logger.info("Enabled CUDA half precision for ASR model on %s.", self._settings.device)
                else:
                    logger.warning(
                        "Skipping CUDA half precision: compute capability %s on %s is below %s, "
                        "where FP16 runs slower than FP32.",
                        cuda_compute_capability(self._settings.device),
                        self._settings.device,
                        MIN_FP16_CAPABILITY,
                    )

            if self._settings.cuda_torch_compile and not meets_capability(
                self._settings.device, MIN_TORCH_COMPILE_CAPABILITY
            ):
                logger.warning(
                    "Skipping torch.compile: compute capability %s on %s is below Triton's minimum %s.",
                    cuda_compute_capability(self._settings.device),
                    self._settings.device,
                    MIN_TORCH_COMPILE_CAPABILITY,
                )
            elif self._settings.cuda_torch_compile:
                encoder = getattr(model, "encoder", None)
                if encoder is not None:
                    try:
                        model.encoder = torch.compile(encoder, mode="reduce-overhead", fullgraph=False)
                        logger.info("Applied torch.compile to ASR encoder on %s.", self._settings.device)
                    except Exception as compile_exc:
                        logger.warning("torch.compile on ASR encoder failed; continuing uncompiled: %s", compile_exc)
        except Exception as exc:
            logger.warning("Unable to fully configure CUDA runtime for ASR model: %s", exc)

    def _configure_decoding(self, model: Any) -> None:
        if not self._settings.device.startswith("cuda"):
            return

        decoding_cfg = getattr(getattr(model, "cfg", None), "decoding", None)
        strategy = getattr(decoding_cfg, "strategy", None)
        if strategy != "greedy_batch":
            return

        if not self._settings.cuda_force_greedy_decoding and meets_capability(
            self._settings.device, MIN_CUDA_GRAPH_DECODER_CAPABILITY
        ):
            return

        try:
            from omegaconf import open_dict

            with open_dict(model.cfg.decoding):
                model.cfg.decoding.strategy = "greedy"

            model.change_decoding_strategy(model.cfg.decoding, verbose=False)
            logger.warning(
                "Adjusted RNNT decoding strategy from 'greedy_batch' to 'greedy' for CUDA compatibility."
            )
        except Exception as exc:
            logger.warning("Unable to adjust RNNT decoding strategy for CUDA compatibility: %s", exc)

    def unload_model(self) -> dict[str, Any]:
        if self._worker_client is not None:
            self._worker_loaded = False
            self._idle_evictor.cancel()
            status = self._worker_client.unload_parakeet()
            release_memory_to_os()
            status["idle_evict_minutes"] = self._idle_evictor.idle_minutes
            return status

        with self._lock:
            self._model = None
            self._half_precision_active = False
        self._idle_evictor.cancel()
        release_memory_to_os(clear_cuda=self._settings.device.startswith("cuda"))
        return self.status()

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> dict[str, Any]:
        if language and language.lower() not in {"en", "english"}:
            raise ValueError("Only English transcription is supported")

        if self._worker_client is not None:
            with self._idle_evictor.use():
                result = self._worker_client.transcribe_parakeet(
                    audio_path,
                    language=language,
                )
                self._worker_loaded = True
                return result

        try:
            with self._idle_evictor.use():
                model = self._model
                if model is None:
                    self.load_model()
                    model = self._model

                if model is None:
                    raise RuntimeError("Parakeet model failed to load")

                install_noisy_dependency_log_filters()
                chunk_plan = self._resolve_chunk_plan(audio_path)
                self._log_chunk_plan(audio_path, chunk_plan)
                return self._transcribe_with_oom_retry(
                    model=model,
                    audio_path=audio_path,
                    chunk_seconds=chunk_plan["chunk_seconds"],
                    duration_seconds=float(chunk_plan.get("duration_seconds") or 0.0),
                )
        finally:
            release_memory_to_os(clear_cuda=self._settings.device.startswith("cuda"))

    def _transcribe_with_oom_retry(
        self,
        *,
        model: Any,
        audio_path: Path,
        chunk_seconds: int | None,
        duration_seconds: float,
    ) -> dict[str, Any]:
        """Transcribe, halving the chunk length after a CUDA out-of-memory error.

        Chunk sizing estimates the memory a pass needs; other GPU users and
        allocator fragmentation can still tip a pass over, so retry smaller
        rather than fail the request.
        """
        while True:
            try:
                if chunk_seconds is None:
                    raw = model.transcribe([str(audio_path)], timestamps=True)
                    try:
                        return self._normalize_raw_result(raw)
                    finally:
                        del raw
                return self._transcribe_chunked(
                    model=model,
                    audio_path=audio_path,
                    chunk_seconds=chunk_seconds,
                )
            except Exception as exc:
                if not _is_cuda_out_of_memory(exc):
                    raise
                current = chunk_seconds or int(max(1.0, duration_seconds))
                minimum = self._settings.cuda_chunk_min_seconds
                if current <= minimum:
                    raise
                next_seconds = max(minimum, current // 2)
                logger.warning(
                    "ASR ran out of CUDA memory with %ss chunks; retrying with %ss chunks.",
                    current,
                    next_seconds,
                )
            # Outside the except block, so the failed pass's traceback (and the
            # tensors its frames reference) is gone before memory is released.
            release_memory_to_os(clear_cuda=True)
            chunk_seconds = next_seconds

    def transcribe_regions(
        self,
        audio_path: Path,
        regions: list[dict[str, Any]],
        *,
        language: str | None = None,
    ) -> dict[str, Any]:
        if language and language.lower() not in {"en", "english"}:
            raise ValueError("Only English transcription is supported")

        if self._worker_client is not None:
            with self._idle_evictor.use():
                result = self._worker_client.transcribe_parakeet_regions(
                    audio_path,
                    regions,
                    language=language,
                )
                self._worker_loaded = True
                return result

        if not regions:
            return {
                "text": "",
                "words": [],
                "segments": [],
                "language": "en",
                "model": self._settings.model_name,
            }

        info = sf.info(str(audio_path))
        sample_rate = int(info.samplerate)
        total_frames = int(info.frames)
        # VAD is the single source of truth for chunk size; do not re-coalesce here.
        asr_regions = regions

        try:
            with self._idle_evictor.use():
                model = self._model
                if model is None:
                    self.load_model()
                    model = self._model

                if model is None:
                    raise RuntimeError("Parakeet model failed to load")

                install_noisy_dependency_log_filters()
                whole_file_region = _single_region_covers_whole_file(
                    asr_regions,
                    total_frames=total_frames,
                    sample_rate=sample_rate,
                )
                if whole_file_region:
                    raw = model.transcribe([str(audio_path)], timestamps=True)
                    try:
                        chunks = [(0.0, self._normalize_raw_result(raw))]
                    finally:
                        del raw
                else:
                    chunk_arrays: list[np.ndarray] = []
                    chunk_offsets: list[float] = []
                    chunk_durations: list[float] = []
                    for region in asr_regions:
                        start_seconds = max(0.0, _safe_float(region.get("start", 0.0)))
                        end_seconds = max(
                            start_seconds,
                            _safe_float(region.get("end", start_seconds)),
                        )
                        start_frame = min(total_frames, max(0, int(start_seconds * sample_rate)))
                        end_frame = min(
                            total_frames,
                            max(start_frame, int(end_seconds * sample_rate)),
                        )
                        if end_frame <= start_frame:
                            continue

                        audio_chunk, _ = sf.read(
                            str(audio_path),
                            start=start_frame,
                            stop=end_frame,
                            dtype="float32",
                            always_2d=False,
                        )
                        if audio_chunk.size == 0:
                            continue

                        chunk_arrays.append(np.ascontiguousarray(audio_chunk, dtype=np.float32))
                        chunk_offsets.append(float(start_frame) / float(sample_rate))
                        chunk_durations.append(float(end_frame - start_frame) / float(sample_rate))

                    if not chunk_arrays:
                        return {
                            "text": "",
                            "words": [],
                            "segments": [],
                            "language": "en",
                            "model": self._settings.model_name,
                        }

                    _log_vad_batch_plan(
                        chunk_durations,
                        chunk_offsets,
                        device=self._settings.device,
                    )
                    batch_size = max(1, int(self._settings.cuda_vad_batch_size))
                    chunks = []
                    for batch_start in range(0, len(chunk_arrays), batch_size):
                        batch_arrays = chunk_arrays[batch_start : batch_start + batch_size]
                        batch_offsets = chunk_offsets[batch_start : batch_start + batch_size]
                        raw = model.transcribe(
                            batch_arrays,
                            timestamps=True,
                        )
                        try:
                            chunks.extend(
                                (offset, self._normalize_raw_result(item))
                                for offset, item in zip(batch_offsets, _iter_transcript_items(raw))
                            )
                        finally:
                            del raw

                return self._merge_chunk_payloads(chunks)
        finally:
            release_memory_to_os(clear_cuda=self._settings.device.startswith("cuda"))

    def _is_loaded(self) -> bool:
        if self._worker_client is not None:
            return self._worker_loaded
        return self._model is not None

    def _resolve_chunk_seconds(self, audio_path: Path) -> int | None:
        return self._resolve_chunk_plan(audio_path)["chunk_seconds"]

    def _resolve_chunk_plan(self, audio_path: Path) -> dict[str, Any]:
        base: dict[str, Any] = {
            "duration_seconds": _audio_duration_seconds(audio_path),
            "gpu_name": None,
            "free_gib": None,
            "total_gib": None,
        }
        duration_seconds = base["duration_seconds"]

        if not self._settings.device.startswith("cuda"):
            return {**base, "chunk_seconds": None, "reason": "non_cuda_device", "chunk_policy": "non_cuda"}
        if not self._settings.cuda_adaptive_chunking:
            return {**base, "chunk_seconds": None, "reason": "adaptive_chunking_disabled", "chunk_policy": "disabled"}

        override = self._settings.cuda_chunk_seconds_override
        if override is not None and override > 0:
            chunk_seconds = override
            if duration_seconds > 0:
                chunk_seconds = min(chunk_seconds, int(max(1.0, duration_seconds)))
            return {**base, "chunk_seconds": max(1, int(chunk_seconds)), "reason": "override", "chunk_policy": "override"}

        available_gib, total_gib, gpu_name = self._cuda_memory_snapshot()
        base.update(gpu_name=gpu_name, total_gib=total_gib)
        if available_gib is None:
            return {**base, "chunk_seconds": None, "reason": "memory_probe_failed", "chunk_policy": "unknown"}
        base["free_gib"] = available_gib

        chunk_seconds = _chunk_seconds_for_available_gib(
            available_gib, half_precision=self._half_precision_active
        )
        chunk_seconds = max(self._settings.cuda_chunk_min_seconds, chunk_seconds)
        chunk_seconds = min(self._settings.cuda_chunk_max_seconds, chunk_seconds)

        if duration_seconds > 0:
            chunk_seconds = min(chunk_seconds, int(max(1.0, duration_seconds)))
            if duration_seconds <= float(chunk_seconds):
                return {**base, "chunk_seconds": None, "reason": "audio_shorter_than_chunk", "chunk_policy": "memory_only"}

        return {**base, "chunk_seconds": max(1, int(chunk_seconds)), "reason": "adaptive", "chunk_policy": "memory_only"}

    def _log_chunk_plan(self, audio_path: Path, plan: dict[str, Any]) -> None:
        message = (
            "ASR request chunk plan: file=%s duration=%.2fs device=%s gpu=%s "
            "policy=%s free_gib=%s total_gib=%s chunk_seconds=%s reason=%s"
        ) % (
            audio_path.name,
            float(plan.get("duration_seconds") or 0.0),
            self._settings.device,
            plan.get("gpu_name") or "unknown",
            plan.get("chunk_policy") or "unknown",
            _fmt_gib(plan.get("free_gib")),
            _fmt_gib(plan.get("total_gib")),
            plan.get("chunk_seconds"),
            plan.get("reason") or "unknown",
        )
        logger.info(message)
        print(message, file=sys.stderr, flush=True)

    def _available_cuda_memory_gib(self) -> float | None:
        free_gib, _, _ = self._cuda_memory_snapshot()
        return free_gib

    def _cuda_memory_snapshot(self) -> tuple[float | None, float | None, str | None]:
        try:
            import torch

            device = torch.device(self._settings.device)
            if device.type != "cuda":
                return None, None, None
            free_bytes, _ = torch.cuda.mem_get_info(device)
            props = torch.cuda.get_device_properties(device)
            total_bytes = getattr(props, "total_memory", None)
            gpu_name = getattr(props, "name", None)
            total_gib = (
                float(total_bytes) / (1024.0**3) if isinstance(total_bytes, (int, float)) and total_bytes > 0 else None
            )
            return float(free_bytes) / (1024.0**3), total_gib, str(gpu_name) if gpu_name else None
        except Exception as exc:
            logger.warning("Unable to inspect available CUDA memory: %s", exc)
            return None, None, None

    def _transcribe_chunked(
        self,
        *,
        model: Any,
        audio_path: Path,
        chunk_seconds: int,
    ) -> dict[str, Any]:
        info = sf.info(str(audio_path))
        sample_rate = int(info.samplerate)
        total_frames = int(info.frames)
        chunk_frames = max(1, int(sample_rate * chunk_seconds))
        overlap_frames = max(0, int(sample_rate * self._settings.cuda_chunk_overlap_seconds))

        if total_frames <= chunk_frames:
            raw = model.transcribe([str(audio_path)], timestamps=True)
            return self._normalize_raw_result(raw)

        chunks: list[tuple[float, dict[str, Any]]] = []
        with tempfile.TemporaryDirectory(prefix="parakeetx-chunks-", dir=str(audio_path.parent)) as tmpdir:
            chunk_dir = Path(tmpdir)
            start_frame = 0
            chunk_index = 0

            while start_frame < total_frames:
                end_frame = min(total_frames, start_frame + chunk_frames)
                audio_chunk, _ = sf.read(
                    str(audio_path),
                    start=start_frame,
                    stop=end_frame,
                    dtype="float32",
                    always_2d=False,
                )
                if audio_chunk.size == 0:
                    break

                chunk_path = chunk_dir / f"chunk_{chunk_index:04d}.wav"
                sf.write(
                    str(chunk_path),
                    np.asarray(audio_chunk, dtype=np.float32),
                    sample_rate,
                    format="WAV",
                    subtype="PCM_16",
                )

                raw_chunk = model.transcribe([str(chunk_path)], timestamps=True)
                try:
                    chunk_payload = self._normalize_raw_result(raw_chunk)
                    chunk_offset_seconds = float(start_frame) / float(sample_rate)
                    chunks.append((chunk_offset_seconds, chunk_payload))
                finally:
                    del raw_chunk

                if end_frame >= total_frames:
                    break

                next_start = end_frame - overlap_frames
                if next_start <= start_frame:
                    next_start = end_frame
                start_frame = next_start
                chunk_index += 1

        return self._merge_chunk_payloads(chunks)

    def _merge_chunk_payloads(
        self,
        chunks: list[tuple[float, dict[str, Any]]],
    ) -> dict[str, Any]:
        merged_words: list[dict[str, Any]] = []
        merged_segments: list[dict[str, Any]] = []
        text_parts: list[str] = []
        segment_id = 0

        for offset_seconds, payload in chunks:
            text = str(payload.get("text", "")).strip()
            if text:
                text_parts.append(text)

            for word in payload.get("words", []):
                merged_words.append(
                    {
                        "word": str(word.get("word", "")),
                        "start": _safe_float(word.get("start", 0.0)) + offset_seconds,
                        "end": _safe_float(word.get("end", 0.0)) + offset_seconds,
                        "confidence": word.get("confidence"),
                    }
                )

            for segment in payload.get("segments", []):
                merged_segments.append(
                    {
                        "id": segment_id,
                        "start": _safe_float(segment.get("start", 0.0)) + offset_seconds,
                        "end": _safe_float(segment.get("end", 0.0)) + offset_seconds,
                        "text": str(segment.get("text") or ""),
                    }
                )
                segment_id += 1

        return {
            "text": " ".join(part for part in text_parts if part).strip(),
            "words": merged_words,
            "segments": merged_segments,
            "language": "en",
            "model": self._settings.model_name,
        }

    def _normalize_raw_result(self, raw: Any) -> dict[str, Any]:
        item = _first_transcript_item(raw)

        text = ""
        words: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []

        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = str(item.get("text", ""))
            words = [self._normalize_word(w) for w in item.get("words", [])]
            segments = [self._normalize_segment(s) for s in item.get("segments", [])]

            timestamps = _transcript_timestamps(item)
            if timestamps:
                if not words:
                    words = [self._normalize_word(w) for w in timestamps.get("word", [])]
                if not segments:
                    segments = [
                        self._normalize_segment(s)
                        for s in timestamps.get("segment", [])
                    ]
        elif item is not None:
            # NeMo commonly returns Hypothesis objects when timestamps=True.
            # Their text/timing lives on attributes rather than dict keys.
            text = str(_get_field(item, "text", default="") or "")
            timestamps = _transcript_timestamps(item)
            if timestamps:
                words = [self._normalize_word(w) for w in timestamps.get("word", [])]
                segments = [
                    self._normalize_segment(s)
                    for s in timestamps.get("segment", [])
                ]

            if not words:
                raw_words = _get_field(item, "words", default=[])
                if isinstance(raw_words, list):
                    words = [self._normalize_word(w) for w in raw_words]

        if not segments and text:
            end = words[-1]["end"] if words else 0.0
            segments = [{"id": 0, "start": 0.0, "end": end, "text": text}]

        return {
            "text": text,
            "words": words,
            "segments": segments,
            "language": "en",
            "model": self._settings.model_name,
        }

    def _normalize_word(self, word: Any) -> dict[str, Any]:
        if not isinstance(word, dict):
            return {
                "word": str(_get_field(word, "word", "text", default=word) or ""),
                "start": _safe_float(_get_field(word, "start", default=0.0)),
                "end": _safe_float(_get_field(word, "end", default=0.0)),
                "confidence": _get_field(word, "confidence", default=None),
            }

        start = _safe_float(word.get("start", word.get("start_offset", 0.0)))
        return {
            "word": str(word.get("word") or word.get("text") or ""),
            "start": start,
            "end": _safe_float(word.get("end", word.get("end_offset", start))),
            "confidence": word.get("confidence"),
        }

    def _normalize_segment(self, segment: Any) -> dict[str, Any]:
        if not isinstance(segment, dict):
            return {
                "id": int(_safe_float(_get_field(segment, "id", default=0))),
                "start": _safe_float(_get_field(segment, "start", default=0.0)),
                "end": _safe_float(_get_field(segment, "end", default=0.0)),
                "text": str(
                    _get_field(segment, "text", "sentence", "segment", default=segment) or ""
                ),
            }

        start = _safe_float(segment.get("start", segment.get("start_offset", 0.0)))
        return {
            "id": int(segment.get("id", 0)),
            "start": start,
            "end": _safe_float(segment.get("end", segment.get("end_offset", start))),
            "text": str(
                segment.get("text")
                or segment.get("sentence")
                or segment.get("segment")
                or ""
            ),
        }


def _first_transcript_item(raw: Any) -> Any:
    item = raw
    while isinstance(item, (list, tuple)) and item:
        item = item[0]
    return item


def _iter_transcript_items(raw: Any) -> list[Any]:
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _transcript_timestamps(item: Any) -> dict[str, Any]:
    for field in ("timestamps", "timestamp", "timestep"):
        timestamps = _get_field(item, field, default=None)
        if isinstance(timestamps, dict):
            return timestamps
    return {}


def _get_field(item: Any, *names: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        for name in names:
            if name in item:
                return item[name]
        return default

    for name in names:
        if hasattr(item, name):
            return getattr(item, name)
    return default


# GPU memory (GiB) one fp32 ASR pass needs on top of the loaded model grows
# with the square of its length (attention). Measured on parakeet-tdt-0.6b-v2
# on a 12 GiB Maxwell card: 300 s -> 3.1, 360 s -> 4.3, 400 s -> 5.4,
# 450 s -> 6.8 GiB. FP16 activations take about half.
_ASR_GIB_PER_SECOND_SQUARED = 3.54e-5
# Share of free memory a pass may plan to use, leaving room for the allocator
# and other processes on the GPU.
_ASR_MEMORY_HEADROOM = 0.8


def _chunk_seconds_for_available_gib(available_gib: float, *, half_precision: bool = False) -> int:
    """Longest single pass expected to fit in the free GPU memory."""
    budget = max(0.0, available_gib) * _ASR_MEMORY_HEADROOM
    if half_precision:
        budget *= 2.0
    return max(1, int(math.sqrt(budget / _ASR_GIB_PER_SECOND_SQUARED)))


def _is_cuda_out_of_memory(exc: BaseException) -> bool:
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(exc).lower() and "cuda" in str(exc).lower()


def _audio_duration_seconds(audio_path: Path) -> float:
    try:
        return float(sf.info(str(audio_path)).duration)
    except Exception:
        return 0.0


def _fmt_gib(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    return "n/a"


def _log_vad_batch_plan(
    chunk_durations: list[float],
    chunk_offsets: list[float],
    *,
    device: str,
) -> None:
    if not chunk_durations:
        return
    total_speech_seconds = sum(chunk_durations)
    max_duration = max(chunk_durations) if chunk_durations else 0.0
    first_offset = chunk_offsets[0] if chunk_offsets else 0.0
    last_offset = chunk_offsets[-1] if chunk_offsets else 0.0
    message = (
        "ASR VAD batch plan: chunks=%s speech_duration=%.2fs max_chunk=%.2fs "
        "device=%s first_offset=%.2fs last_offset=%.2fs"
    ) % (
        len(chunk_durations),
        total_speech_seconds,
        max_duration,
        device,
        first_offset,
        last_offset,
    )
    logger.info(message)
    print(message, file=sys.stderr, flush=True)


def _single_region_covers_whole_file(
    regions: list[dict[str, Any]],
    *,
    total_frames: int,
    sample_rate: int,
) -> bool:
    if len(regions) != 1:
        return False

    region = regions[0]
    start_frame = max(0, int(_safe_float(region.get("start", 0.0)) * sample_rate))
    end_frame = int(_safe_float(region.get("end", 0.0)) * sample_rate)
    frame_tolerance = max(1, int(sample_rate * 0.01))
    return start_frame <= frame_tolerance and end_frame >= total_frames - frame_tolerance


def _ensure_extracted_nemo_cache(
    nemo_file: Path,
    *,
    SaveRestoreConnector: Any,
) -> Path:
    extracted_dir = nemo_file.with_name(f"{nemo_file.name}.extracted")
    if _is_extracted_nemo_dir_complete(extracted_dir):
        return extracted_dir

    tmpdir = extracted_dir.with_name(f"{extracted_dir.name}.tmp")
    if tmpdir.exists():
        shutil.rmtree(tmpdir)
    tmpdir.mkdir(parents=True)
    try:
        SaveRestoreConnector._unpack_nemo_file(str(nemo_file), str(tmpdir))
        if not _is_extracted_nemo_dir_complete(tmpdir):
            raise RuntimeError(f"Extracted NeMo cache is incomplete: {tmpdir}")
        if extracted_dir.exists():
            shutil.rmtree(extracted_dir)
        tmpdir.rename(extracted_dir)
    except Exception:
        if tmpdir.exists():
            shutil.rmtree(tmpdir, ignore_errors=True)
        raise

    logger.info("Prepared extracted NeMo cache at %s.", extracted_dir)
    return extracted_dir


def _is_extracted_nemo_dir_complete(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "model_config.yaml").is_file()
        and (path / "model_weights.ckpt").is_file()
    )


def _build_save_restore_connector(
    SaveRestoreConnector: Any,
    *,
    torch_load_mmap: bool,
    use_safetensors: bool = False,
    target_device: str = "cpu",
) -> Any:
    if not torch_load_mmap and not use_safetensors:
        return SaveRestoreConnector()

    class FastSaveRestoreConnector(SaveRestoreConnector):
        @staticmethod
        def _load_state_dict_from_disk(model_weights, map_location="cpu"):
            import torch

            if use_safetensors:
                try:
                    safetensors_path = _ensure_safetensors_weights(Path(model_weights))
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Safetensors fast-load conversion failed; falling back to torch.load: %s",
                        exc,
                    )
                else:
                    from safetensors.torch import load_file

                    device = _safetensors_device(map_location, target_device)
                    try:
                        return load_file(str(safetensors_path), device=device)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Safetensors load failed; falling back to torch.load: %s",
                            exc,
                        )

            if torch_load_mmap:
                try:
                    return torch.load(
                        model_weights,
                        map_location=map_location,
                        weights_only=True,
                        mmap=True,
                    )
                except TypeError:
                    pass
            return torch.load(
                model_weights,
                map_location=map_location,
                weights_only=True,
            )

    return FastSaveRestoreConnector()


def _safetensors_device(map_location: Any, target_device: str) -> str:
    import torch

    candidate = map_location
    if isinstance(candidate, torch.device):
        candidate = str(candidate)
    if not isinstance(candidate, str) or not candidate:
        candidate = target_device or "cpu"
    if candidate.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return candidate


def _ensure_safetensors_weights(ckpt_path: Path) -> Path:
    safetensors_path = ckpt_path.with_suffix(".safetensors")
    if safetensors_path.is_file():
        return safetensors_path

    import torch
    from safetensors.torch import save_file

    logger.info("Converting %s to safetensors for fast load (one-time).", ckpt_path)
    try:
        state_dict = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        state_dict = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=True,
        )

    flat: dict[str, Any] = {}
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(
                f"Cannot convert checkpoint to safetensors: entry {key!r} is not a tensor"
            )
        tensor = value
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        flat[key] = tensor.detach().clone()

    tmp_path = safetensors_path.with_suffix(".safetensors.tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        save_file(flat, str(tmp_path))
        tmp_path.rename(safetensors_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    logger.info("Wrote safetensors weights at %s.", safetensors_path)
    return safetensors_path
