from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from parakeetx_api_server.config import ParakeetSettings
from parakeetx_api_server.model_managers.parakeet_manager import (
    ParakeetModelManager,
    _build_save_restore_connector,
    _ensure_extracted_nemo_cache,
    _is_extracted_nemo_dir_complete,
    _chunk_seconds_for_available_gib,
)


def _write_silent_wav(path: Path, *, duration_seconds: float, sample_rate: int = 16_000) -> None:
    frames = max(1, int(duration_seconds * sample_rate))
    samples = np.zeros(frames, dtype=np.float32)
    sf.write(str(path), samples, sample_rate, format="WAV", subtype="PCM_16")


def test_chunk_seconds_for_available_gib_fits_measured_memory_need() -> None:
    assert _chunk_seconds_for_available_gib(1.4) == 177
    assert _chunk_seconds_for_available_gib(3.0) == 260
    assert _chunk_seconds_for_available_gib(6.0) == 368
    # 12 GiB Maxwell card with the model loaded: a 528 s pass ran out of
    # memory there, so 600 s audio is split into passes of at most 445 s.
    assert _chunk_seconds_for_available_gib(8.77) == 445
    assert _chunk_seconds_for_available_gib(24.0) == 736
    # FP16 activations take about half the memory.
    assert _chunk_seconds_for_available_gib(6.0, half_precision=True) == 520


def test_chunk_seconds_stay_within_free_memory_with_headroom() -> None:
    for free_gib in (1.0, 2.5, 5.0, 8.77, 11.0):
        seconds = _chunk_seconds_for_available_gib(free_gib)
        need_gib = 3.54e-5 * seconds * seconds
        assert need_gib <= free_gib * 0.8


def test_resolve_chunk_seconds_uses_available_cuda_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=600.0)

    settings = ParakeetSettings(
        device="cuda",
        cuda_adaptive_chunking=True,
        cuda_chunk_min_seconds=30,
        cuda_chunk_max_seconds=1200,
    )
    manager = ParakeetModelManager(settings)
    monkeypatch.setattr(manager, "_available_cuda_memory_gib", lambda: 5.5)
    monkeypatch.setattr(
        manager,
        "_cuda_memory_snapshot",
        lambda: (5.5, 12.0, "NVIDIA GeForce GTX TITAN X"),
    )

    assert manager._resolve_chunk_seconds(audio_path) == 352


def test_resolve_chunk_seconds_default_cap_keeps_modern_cuda_chunks_conservative(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=1558.0)

    settings = ParakeetSettings(
        device="cuda",
        cuda_adaptive_chunking=True,
    )
    manager = ParakeetModelManager(settings)
    # Compute capability 12.0 runs the model in half precision.
    manager._half_precision_active = True
    monkeypatch.setattr(
        manager,
        "_cuda_memory_snapshot",
        lambda: (9.92, 15.92, "NVIDIA GeForce RTX 5070 Ti"),
    )

    assert manager._resolve_chunk_seconds(audio_path) == 600


def test_transcribe_chunked_merges_offsets(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=5.0)

    settings = ParakeetSettings(
        device="cuda",
        cuda_adaptive_chunking=True,
        cuda_chunk_seconds_override=2,
        cuda_chunk_overlap_seconds=0.0,
    )
    manager = ParakeetModelManager(settings)

    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def transcribe(self, audio_paths, timestamps=True):
            _ = timestamps
            name = Path(audio_paths[0]).name
            self.calls.append(name)
            if name == "chunk_0000.wav":
                return {
                    "text": "hello",
                    "words": [{"word": "hello", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "hello"}],
                }
            if name == "chunk_0001.wav":
                return {
                    "text": "world",
                    "words": [{"word": "world", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "world"}],
                }
            if name == "chunk_0002.wav":
                return {
                    "text": "again",
                    "words": [{"word": "again", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "again"}],
                }
            return {"text": "fallback", "words": [], "segments": []}

    fake_model = FakeModel()
    manager._model = fake_model

    payload = manager.transcribe(audio_path)

    assert payload["text"] == "hello world again"
    assert [segment["id"] for segment in payload["segments"]] == [0, 1, 2]
    assert payload["segments"][0]["start"] == pytest.approx(0.0)
    assert payload["segments"][1]["start"] == pytest.approx(2.0)
    assert payload["segments"][2]["start"] == pytest.approx(4.0)
    assert payload["words"][0]["start"] == pytest.approx(0.0)
    assert payload["words"][1]["start"] == pytest.approx(2.0)
    assert payload["words"][2]["start"] == pytest.approx(4.0)
    assert fake_model.calls == ["chunk_0000.wav", "chunk_0001.wav", "chunk_0002.wav"]


def test_transcribe_regions_merges_vad_offsets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=10.0)

    manager = ParakeetModelManager(ParakeetSettings())

    class FakeModel:
        def __init__(self) -> None:
            self.durations: list[float] = []

        def transcribe(self, audio_paths, timestamps=True):
            _ = timestamps
            self.durations.extend(
                float(np.asarray(path).shape[0]) / 16_000 for path in audio_paths
            )
            return [
                {
                    "text": "hello",
                    "words": [{"word": "hello", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "hello"}],
                    "language": "en",
                },
                {
                    "text": "world",
                    "words": [{"word": "world", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "world"}],
                    "language": "en",
                },
            ]

    fake_model = FakeModel()
    manager._model = fake_model

    payload = manager.transcribe_regions(
        audio_path,
        [{"start": 2.0, "end": 3.0}, {"start": 7.0, "end": 8.0}],
    )

    assert payload["text"] == "hello world"
    assert payload["words"][0]["start"] == pytest.approx(2.0)
    assert payload["words"][1]["start"] == pytest.approx(7.0)
    assert payload["segments"][0]["start"] == pytest.approx(2.0)
    assert payload["segments"][1]["start"] == pytest.approx(7.0)
    assert fake_model.durations == pytest.approx([1.0, 1.0])


def test_transcribe_regions_reuses_source_when_vad_covers_full_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=10.0)

    manager = ParakeetModelManager(ParakeetSettings())

    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def transcribe(self, audio_paths, timestamps=True):
            _ = timestamps
            self.calls.append([Path(path).name for path in audio_paths])
            return {
                "text": "full",
                "words": [{"word": "full", "start": 0.0, "end": 0.5}],
                "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "full"}],
                "language": "en",
            }

    def fail_write(*args, **kwargs) -> None:
        _ = args, kwargs
        raise AssertionError("full-file VAD region should not be rewritten")

    fake_model = FakeModel()
    manager._model = fake_model
    monkeypatch.setattr(sf, "write", fail_write)

    payload = manager.transcribe_regions(audio_path, [{"start": 0.0, "end": 10.0}])

    assert payload["text"] == "full"
    assert fake_model.calls == [["audio.wav"]]


def test_transcribe_regions_batches_vad_regions_as_arrays(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=10.0)

    manager = ParakeetModelManager(ParakeetSettings(device="cuda"))
    monkeypatch.setattr(
        manager,
        "_resolve_chunk_plan",
        lambda path: {
            "chunk_seconds": 5,
            "reason": "test",
            "duration_seconds": 10.0,
            "chunk_policy": "test",
            "gpu_name": None,
            "free_gib": None,
            "total_gib": None,
        },
    )

    class FakeModel:
        def __init__(self) -> None:
            self.durations: list[float] = []

        def transcribe(self, audio_paths, timestamps=True):
            _ = timestamps
            self.durations.extend(
                float(np.asarray(path).shape[0]) / 16_000 for path in audio_paths
            )
            return [
                {
                    "text": "first",
                    "words": [{"word": "first", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "first"}],
                    "language": "en",
                },
                {
                    "text": "middle",
                    "words": [{"word": "middle", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "middle"}],
                    "language": "en",
                },
                {
                    "text": "second",
                    "words": [{"word": "second", "start": 0.0, "end": 0.5}],
                    "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "second"}],
                    "language": "en",
                },
            ]

    fake_model = FakeModel()
    manager._model = fake_model

    payload = manager.transcribe_regions(
        audio_path,
        [
            {"start": 0.0, "end": 2.0},
            {"start": 3.0, "end": 4.0},
            {"start": 6.0, "end": 8.0},
        ],
    )

    assert fake_model.durations == pytest.approx([2.0, 1.0, 2.0])
    assert payload["words"][0]["start"] == pytest.approx(0.0)
    assert payload["words"][1]["start"] == pytest.approx(3.0)
    assert payload["words"][2]["start"] == pytest.approx(6.0)


def test_normalize_raw_result_handles_nemo_hypothesis_object() -> None:
    settings = ParakeetSettings()
    manager = ParakeetModelManager(settings)

    hypothesis = types.SimpleNamespace(
        text="hello world",
        timestamp={
            "word": [
                {"word": "hello", "start": 0.1, "end": 0.4},
                {"word": "world", "start": 0.5, "end": 0.9},
            ],
            "segment": [
                {"segment": "hello world", "start": 0.1, "end": 0.9},
            ],
        },
    )

    payload = manager._normalize_raw_result([hypothesis])

    assert payload["text"] == "hello world"
    assert payload["words"] == [
        {"word": "hello", "start": 0.1, "end": 0.4, "confidence": None},
        {"word": "world", "start": 0.5, "end": 0.9, "confidence": None},
    ]
    assert payload["segments"] == [
        {"id": 0, "start": 0.1, "end": 0.9, "text": "hello world"},
    ]


def test_normalize_raw_result_unwraps_nested_nemo_result() -> None:
    settings = ParakeetSettings()
    manager = ParakeetModelManager(settings)

    hypothesis = types.SimpleNamespace(text="nested transcript", timestamp={})

    payload = manager._normalize_raw_result([[hypothesis]])

    assert payload["text"] == "nested transcript"
    assert payload["segments"] == [
        {"id": 0, "start": 0.0, "end": 0.0, "text": "nested transcript"},
    ]


def test_configure_cuda_runtime_moves_model_and_enables_half(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ParakeetSettings(device="cuda", cuda_half_precision=True)
    manager = ParakeetModelManager(settings)

    class FakeModel:
        def __init__(self) -> None:
            self.moved_to = None
            self.half_called = False

        def to(self, device):
            self.moved_to = device
            return self

        def half(self):
            self.half_called = True
            return self

    fake_torch = types.SimpleNamespace(device=lambda value: f"device:{value}")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    model = FakeModel()
    manager._configure_cuda_runtime(model)

    assert model.moved_to == "device:cuda"
    assert model.half_called is True


def test_configure_decoding_leaves_greedy_batch_by_default() -> None:
    settings = ParakeetSettings(device="cuda")
    manager = ParakeetModelManager(settings)
    decoding = types.SimpleNamespace(strategy="greedy_batch")
    model = types.SimpleNamespace(
        cfg=types.SimpleNamespace(decoding=decoding),
        change_decoding_strategy=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("should not change decoding strategy")
        ),
    )

    manager._configure_decoding(model)

    assert decoding.strategy == "greedy_batch"


def test_configure_decoding_can_force_greedy(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ParakeetSettings(device="cuda", cuda_force_greedy_decoding=True)
    manager = ParakeetModelManager(settings)
    decoding = types.SimpleNamespace(strategy="greedy_batch")
    calls: list[str] = []

    class FakeOpenDict:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self.value

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_omegaconf = types.SimpleNamespace(open_dict=FakeOpenDict)
    monkeypatch.setitem(sys.modules, "omegaconf", fake_omegaconf)

    def change_decoding_strategy(value, *, verbose):
        assert value is decoding
        assert verbose is False
        calls.append(value.strategy)

    model = types.SimpleNamespace(
        cfg=types.SimpleNamespace(decoding=decoding),
        change_decoding_strategy=change_decoding_strategy,
    )

    manager._configure_decoding(model)

    assert decoding.strategy == "greedy"
    assert calls == ["greedy"]


def test_configure_decoding_uses_greedy_on_old_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    from parakeetx_api_server.model_managers import device_capability

    monkeypatch.setattr(device_capability, "cuda_compute_capability", lambda _device: (5, 2))
    manager = ParakeetModelManager(ParakeetSettings(device="cuda"))
    decoding = types.SimpleNamespace(strategy="greedy_batch")
    calls: list[str] = []

    class FakeOpenDict:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self.value

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setitem(sys.modules, "omegaconf", types.SimpleNamespace(open_dict=FakeOpenDict))
    model = types.SimpleNamespace(
        cfg=types.SimpleNamespace(decoding=decoding),
        change_decoding_strategy=lambda value, *, verbose: calls.append(value.strategy),
    )

    manager._configure_decoding(model)

    assert calls == ["greedy"]


def test_log_chunk_plan_emits_one_line(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=30.0)

    settings = ParakeetSettings(device="cuda", cuda_adaptive_chunking=True)
    manager = ParakeetModelManager(settings)
    caplog.set_level("INFO")
    manager._log_chunk_plan(
        audio_path,
        {
            "chunk_seconds": 60,
            "reason": "adaptive",
            "duration_seconds": 30.0,
            "chunk_policy": "default",
            "gpu_name": "NVIDIA RTX 3070",
            "free_gib": 7.2,
            "total_gib": 8.0,
        },
    )

    assert "ASR request chunk plan" in caplog.text
    assert "chunk_seconds=60" in caplog.text


def test_process_isolated_parakeet_manager_delegates_to_worker(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=1.0)

    class FakeWorker:
        def __init__(self) -> None:
            self.unloaded = False

        def parakeet_status(self):
            raise AssertionError("status should not call the model worker")

        def _status(self):
            return {
                "loaded": False,
                "model_name": "nvidia/parakeet-tdt-0.6b-v2",
                "device": "cuda",
                "idle_evict_minutes": None,
            }

        def transcribe_parakeet(self, path, *, language):
            assert path == audio_path
            assert language is None
            return {"text": "hello", "words": [], "segments": [], "language": "en"}

        def transcribe_parakeet_regions(self, path, regions, *, language):
            assert path == audio_path
            assert regions == [{"start": 0.0, "end": 1.0}]
            assert language is None
            return {"text": "region", "words": [], "segments": [], "language": "en"}

        def unload_parakeet(self):
            self.unloaded = True
            return self._status()

    worker = FakeWorker()
    manager = ParakeetModelManager(
        ParakeetSettings(device="cuda"),
        idle_evict_minutes=1,
        worker_client=worker,
    )

    assert manager.transcribe(audio_path)["text"] == "hello"
    assert manager.transcribe_regions(audio_path, [{"start": 0.0, "end": 1.0}])["text"] == "region"
    assert manager.status()["idle_evict_minutes"] == 1
    assert manager.status()["loaded"] is True
    manager.unload_model()
    assert worker.unloaded is True


def test_ensure_extracted_nemo_cache_reuses_complete_directory(tmp_path: Path) -> None:
    nemo_file = tmp_path / "model.nemo"
    nemo_file.write_bytes(b"fake")
    extracted = tmp_path / "model.nemo.extracted"
    extracted.mkdir()
    (extracted / "model_config.yaml").write_text("model: {}\n")
    (extracted / "model_weights.ckpt").write_bytes(b"weights")

    class FakeConnector:
        called = False

        @staticmethod
        def _unpack_nemo_file(path2file: str, out_folder: str) -> str:
            _ = path2file
            _ = out_folder
            FakeConnector.called = True
            return out_folder

    assert _ensure_extracted_nemo_cache(nemo_file, SaveRestoreConnector=FakeConnector) == extracted
    assert FakeConnector.called is False


def test_ensure_extracted_nemo_cache_extracts_when_missing(tmp_path: Path) -> None:
    nemo_file = tmp_path / "model.nemo"
    nemo_file.write_bytes(b"fake")

    class FakeConnector:
        @staticmethod
        def _unpack_nemo_file(path2file: str, out_folder: str) -> str:
            _ = path2file
            out = Path(out_folder)
            (out / "model_config.yaml").write_text("model: {}\n")
            (out / "model_weights.ckpt").write_bytes(b"weights")
            return out_folder

    extracted = _ensure_extracted_nemo_cache(nemo_file, SaveRestoreConnector=FakeConnector)

    assert extracted == tmp_path / "model.nemo.extracted"
    assert _is_extracted_nemo_dir_complete(extracted)


def test_build_save_restore_connector_can_disable_mmap() -> None:
    class FakeConnector:
        pass

    connector = _build_save_restore_connector(FakeConnector, torch_load_mmap=False)

    assert type(connector) is FakeConnector


class _CudaOutOfMemory(RuntimeError):
    pass


_CudaOutOfMemory.__name__ = "OutOfMemoryError"


def _oom_test_manager(min_seconds: int = 30) -> ParakeetModelManager:
    return ParakeetModelManager(
        ParakeetSettings(device="cuda", cuda_adaptive_chunking=True, cuda_chunk_min_seconds=min_seconds)
    )


def test_transcribe_retries_with_half_size_chunks_after_cuda_oom(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=4.0)
    manager = _oom_test_manager(min_seconds=1)
    released: list[bool] = []
    monkeypatch.setattr(
        "parakeetx_api_server.model_managers.parakeet_manager.release_memory_to_os",
        lambda clear_cuda=False: released.append(clear_cuda),
    )
    attempts: list[int | None] = []

    def fake_chunked(*, model, audio_path, chunk_seconds):
        attempts.append(chunk_seconds)
        return {"text": "ok", "words": [], "segments": [], "language": "en", "model": "m"}

    class FakeModel:
        def transcribe(self, audio_paths, timestamps=True):
            attempts.append(None)
            raise _CudaOutOfMemory("CUDA out of memory. Tried to allocate 1.68 GiB.")

    monkeypatch.setattr(manager, "_transcribe_chunked", fake_chunked)
    payload = manager._transcribe_with_oom_retry(
        model=FakeModel(), audio_path=audio_path, chunk_seconds=None, duration_seconds=4.0
    )

    assert payload["text"] == "ok"
    assert attempts == [None, 2]
    assert released == [True]


def test_transcribe_oom_retry_stops_at_minimum_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=1.0)
    manager = _oom_test_manager(min_seconds=30)
    monkeypatch.setattr(
        "parakeetx_api_server.model_managers.parakeet_manager.release_memory_to_os",
        lambda clear_cuda=False: None,
    )
    calls: list[int] = []

    def always_oom(*, model, audio_path, chunk_seconds):
        calls.append(chunk_seconds)
        raise _CudaOutOfMemory("CUDA out of memory.")

    monkeypatch.setattr(manager, "_transcribe_chunked", always_oom)
    with pytest.raises(_CudaOutOfMemory):
        manager._transcribe_with_oom_retry(
            model=object(), audio_path=audio_path, chunk_seconds=120, duration_seconds=600.0
        )
    assert calls == [120, 60, 30]


def test_transcribe_does_not_retry_other_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=1.0)
    manager = _oom_test_manager()
    calls: list[int] = []

    def broken(*, model, audio_path, chunk_seconds):
        calls.append(chunk_seconds)
        raise RuntimeError("decoder exploded")

    monkeypatch.setattr(manager, "_transcribe_chunked", broken)
    with pytest.raises(RuntimeError, match="decoder exploded"):
        manager._transcribe_with_oom_retry(
            model=object(), audio_path=audio_path, chunk_seconds=120, duration_seconds=600.0
        )
    assert calls == [120]


def test_transcribe_oom_retry_tries_the_minimum_before_giving_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio_path = tmp_path / "audio.wav"
    _write_silent_wav(audio_path, duration_seconds=1.0)
    manager = _oom_test_manager(min_seconds=30)
    monkeypatch.setattr(
        "parakeetx_api_server.model_managers.parakeet_manager.release_memory_to_os",
        lambda clear_cuda=False: None,
    )
    calls: list[int] = []

    def oom_above_minimum(*, model, audio_path, chunk_seconds):
        calls.append(chunk_seconds)
        if chunk_seconds > 30:
            raise _CudaOutOfMemory("CUDA out of memory.")
        return {"text": "ok", "words": [], "segments": [], "language": "en", "model": "m"}

    monkeypatch.setattr(manager, "_transcribe_chunked", oom_above_minimum)
    payload = manager._transcribe_with_oom_retry(
        model=object(), audio_path=audio_path, chunk_seconds=45, duration_seconds=600.0
    )
    assert payload["text"] == "ok"
    assert calls == [45, 30]
