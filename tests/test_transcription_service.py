from __future__ import annotations

import asyncio
import io
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import UploadFile

from parakeetx_api_server.model_managers.vad_manager import VadOptions
from parakeetx_api_server.services import transcription as transcription_module
from parakeetx_api_server.services.transcription import TranscriptionService


class _FakeParakeetManager:
    configured_model_name = "nvidia/parakeet-tdt-0.6b-v2"

    def __init__(self) -> None:
        self.call_count = 0
        self._lock = threading.Lock()

    def transcribe(self, path, *, language):
        _ = path
        _ = language
        with self._lock:
            self.call_count += 1
            call_number = self.call_count
        time.sleep(0.05)
        return {
            "text": f"call {call_number}",
            "language": "en",
            "model": self.configured_model_name,
            "words": [{"word": "hello", "start": 0.0, "end": 0.4}],
            "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "hello"}],
        }

    def transcribe_regions(self, path, regions, *, language):
        _ = regions
        return self.transcribe(path, language=language)

    def unload_model(self):
        return {"loaded": False}


class _FakeDiarizationManager:
    def __init__(self) -> None:
        self.call_count = 0
        self._lock = threading.Lock()

    def diarize(self, path):
        _ = path
        with self._lock:
            self.call_count += 1
        return [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]

    def diarize_regions(self, path, regions):
        _ = regions
        return self.diarize(path)


class _FakeVadManager:
    def detect(self, path, options):
        _ = path
        _ = options
        return []


class _FakeForcedAlignmentManager:
    settings = SimpleNamespace(method="qwen")

    def align_segments(self, path, *, segments, language):
        _ = path
        _ = language
        return [
            {"word": segment["text"], "start": segment["start"], "end": segment["end"]}
            for segment in segments
        ]


def _make_service() -> tuple[TranscriptionService, _FakeParakeetManager, _FakeDiarizationManager]:
    parakeet = _FakeParakeetManager()
    diarization = _FakeDiarizationManager()
    return (
        TranscriptionService(
            parakeet_manager=parakeet,
            diarization_manager=diarization,
            vad_manager=_FakeVadManager(),
            forced_alignment_manager=_FakeForcedAlignmentManager(),
            max_concurrency=1,
        ),
        parakeet,
        diarization,
    )


def _upload(data: bytes) -> UploadFile:
    return UploadFile(filename="sample.wav", file=io.BytesIO(data))


def _vad_options() -> VadOptions:
    return VadOptions(
        enabled=False,
        method="silero",
        vad_onset=0.5,
        vad_offset=0.36,
        chunk_size=30.0,
        min_speech_duration_ms=250,
        min_silence_duration_ms=100,
        speech_pad_ms=200,
    )


async def _transcribe(
    service: TranscriptionService,
    data: bytes,
    *,
    diarize: bool = False,
) -> dict:
    return await service.transcribe_upload(
        upload=_upload(data),
        language=None,
        diarize=diarize,
        vad_options=_vad_options(),
        forced_alignment=False,
    )


async def _gather_transcriptions(*coroutines):
    return await asyncio.gather(*coroutines)


def test_identical_inflight_uploads_share_the_same_work(monkeypatch):
    def fake_normalize(input_path, output_path):
        shutil.copyfile(input_path, output_path)
        return output_path

    monkeypatch.setattr(transcription_module, "normalize_audio_to_wav", fake_normalize)
    service, parakeet, diarization = _make_service()

    first, second = asyncio.run(
        _gather_transcriptions(
            _transcribe(service, b"same audio bytes"),
            _transcribe(service, b"same audio bytes"),
        )
    )

    assert first == second
    assert first is not second
    first["words"][0]["word"] = "mutated"
    assert second["words"][0]["word"] == "hello"
    assert parakeet.call_count == 1
    assert diarization.call_count == 0


def test_identical_audio_with_different_options_does_not_share_work(monkeypatch):
    def fake_normalize(input_path, output_path):
        shutil.copyfile(input_path, output_path)
        return output_path

    monkeypatch.setattr(transcription_module, "normalize_audio_to_wav", fake_normalize)
    service, parakeet, diarization = _make_service()

    plain, diarized = asyncio.run(
        _gather_transcriptions(
            _transcribe(service, b"same audio bytes", diarize=False),
            _transcribe(service, b"same audio bytes", diarize=True),
        )
    )

    assert {plain["text"], diarized["text"]} == {"call 1", "call 2"}
    assert plain["diarization"] == []
    assert diarized["diarization"] == [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]
    assert parakeet.call_count == 2
    assert diarization.call_count == 1


class _CollapsingForcedAlignmentManager(_FakeForcedAlignmentManager):
    def align_segments(self, path, *, segments, language):
        _ = path
        _ = language
        return [{"word": "hello", "start": 0.9, "end": 0.9}]


def test_collapsed_forced_alignment_keeps_native_word_timings(monkeypatch):
    def fake_normalize(input_path, output_path):
        shutil.copyfile(input_path, output_path)
        return output_path

    monkeypatch.setattr(transcription_module, "normalize_audio_to_wav", fake_normalize)
    service = TranscriptionService(
        parakeet_manager=_FakeParakeetManager(),
        diarization_manager=_FakeDiarizationManager(),
        vad_manager=_FakeVadManager(),
        forced_alignment_manager=_CollapsingForcedAlignmentManager(),
        max_concurrency=1,
    )

    result = asyncio.run(
        service.transcribe_upload(
            upload=_upload(b"audio"),
            language=None,
            diarize=False,
            vad_options=_vad_options(),
            forced_alignment=True,
        )
    )

    assert result["words"] == [{"word": "hello", "start": 0.0, "end": 0.4}]

def test_embedding_flag_is_separate_from_plain_inflight_and_aligns_labels(monkeypatch):
    monkeypatch.setattr(transcription_module, "normalize_audio_to_wav", lambda src, dst: shutil.copyfile(src, dst))
    service, _, diarization = _make_service()
    diarization.embedding_model = "speakrs/model"
    original = diarization.diarize

    def diarize_with_embeddings(path, *, return_embeddings=False):
        segments = original(path)
        return (segments, {"SPEAKER_00": [0.1, 0.2]}) if return_embeddings else segments

    diarization.diarize = diarize_with_embeddings
    plain, enhanced = asyncio.run(_gather_transcriptions(
        _transcribe(service, b"same", diarize=True),
        service.transcribe_upload(
            upload=_upload(b"same"), language=None, diarize=True,
            vad_options=_vad_options(), forced_alignment=False, speaker_embeddings=True,
        ),
    ))
    assert "speaker_embeddings" not in plain
    assert enhanced["speaker_embeddings"] == {"SPEAKER_00": [0.1, 0.2]}
    assert enhanced["speaker_embedding_model"] == "speakrs/model"
    assert set(enhanced["speaker_embeddings"]) == {enhanced["segments"][0]["speaker"]}


def test_vad_path_requests_embeddings_and_diarize_false_omits_them(monkeypatch):
    monkeypatch.setattr(
        transcription_module, "normalize_audio_to_wav", lambda src, dst: shutil.copyfile(src, dst)
    )
    service, _, diarization = _make_service()
    diarization.embedding_model = "pyannote/test:speaker-embeddings"
    calls = []

    def diarize_regions(path, regions, *, return_embeddings=False):
        calls.append(return_embeddings)
        segs = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_01"}]
        return (segs, {"SPEAKER_01": [0.3, 0.4], "SPEAKER_99": [0.9, 0.9]}) if return_embeddings else segs

    diarization.diarize_regions = diarize_regions
    service._vad_manager.detect = lambda path, options: [
        {"start": 0.0, "end": 1.0, "segments": [(0.0, 1.0)]}
    ]
    vad_on = replace(_vad_options(), enabled=True)
    with_emb = asyncio.run(
        service.transcribe_upload(
            upload=_upload(b"vad-audio"),
            language=None,
            diarize=True,
            vad_options=vad_on,
            forced_alignment=False,
            speaker_embeddings=True,
        )
    )
    no_diar = asyncio.run(
        service.transcribe_upload(
            upload=_upload(b"no-diar-audio"),
            language=None,
            diarize=False,
            vad_options=_vad_options(),
            forced_alignment=False,
            speaker_embeddings=True,
        )
    )
    assert calls == [True]
    assert with_emb["speaker_embeddings"] == {"SPEAKER_01": [0.3, 0.4]}
    assert with_emb["speaker_embedding_model"] == "pyannote/test:speaker-embeddings"
    assert with_emb["segments"][0]["speaker"] == "SPEAKER_01"
    assert "speaker_embeddings" not in no_diar
    assert "speaker_embedding_model" not in no_diar


def test_diarize_upload_returns_turns_and_embeddings_without_asr(monkeypatch, tmp_path):
    import io

    import numpy as np
    import soundfile as sf

    monkeypatch.setattr(
        transcription_module, "normalize_audio_to_wav", lambda src, dst: shutil.copyfile(src, dst)
    )
    service, parakeet, diarization = _make_service()
    diarization.embedding_model = "speakrs/model"

    def no_asr(*args, **kwargs):
        raise AssertionError("diarization-only requests must not run ASR")

    parakeet.transcribe = no_asr

    def diarize(path, *, return_embeddings=False):
        assert return_embeddings is True
        return (
            [{"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"}],
            {"SPEAKER_00": [0.1, 0.2], "SPEAKER_09": [0.3, 0.4]},
        )

    diarization.diarize = diarize
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(32000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")

    result = asyncio.run(service.diarize_upload(upload=_upload(buffer.getvalue())))

    assert result == {
        "duration": 2.0,
        "diarization": [{"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"}],
        "speaker_embeddings": {"SPEAKER_00": [0.1, 0.2]},
        "speaker_embedding_model": "speakrs/model",
    }


def _wav_bytes(seconds: float = 1.0) -> bytes:
    import io

    import numpy as np
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_diarize_upload_unloads_asr_first_when_configured(monkeypatch):
    monkeypatch.setattr(
        transcription_module, "normalize_audio_to_wav", lambda src, dst: shutil.copyfile(src, dst)
    )
    service, parakeet, diarization = _make_service()
    service._unload_asr_before_diarization = True
    diarization.embedding_model = "m"
    order: list[str] = []
    parakeet.unload_model = lambda: order.append("unload") or {"loaded": False}

    def diarize(path, *, return_embeddings=False):
        order.append("diarize")
        return [], {}

    diarization.diarize = diarize
    asyncio.run(service.diarize_upload(upload=_upload(_wav_bytes())))
    assert order == ["unload", "diarize"]


def test_cancelled_diarize_keeps_slot_until_work_finishes(monkeypatch):
    monkeypatch.setattr(
        transcription_module, "normalize_audio_to_wav", lambda src, dst: shutil.copyfile(src, dst)
    )
    service, _, diarization = _make_service()
    diarization.embedding_model = "m"
    started = threading.Event()
    release = threading.Event()
    seen_dirs: list[Path] = []

    def diarize(path, *, return_embeddings=False):
        seen_dirs.append(Path(path).parent)
        started.set()
        release.wait(5)
        return [], {}

    diarization.diarize = diarize

    async def scenario():
        caller = asyncio.create_task(service.diarize_upload(upload=_upload(_wav_bytes())))
        await asyncio.to_thread(started.wait, 5)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        # The thread is still running: the slot and the temp files stay taken.
        assert service._semaphore.locked()
        assert seen_dirs[0].exists()
        release.set()
        await asyncio.gather(*service._background_tasks)
        assert not service._semaphore.locked()
        assert not seen_dirs[0].exists()

    asyncio.run(scenario())
