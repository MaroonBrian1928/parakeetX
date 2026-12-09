from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from parakeetx_api_server.config import DiarizationSettings
from parakeetx_api_server.model_managers.diarization_manager import (
    DiarizationModelManager,
    _map_compact_diarization_to_original,
    _speech_intervals_from_vad_regions,
)


def test_diarization_uses_waveform_input(monkeypatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    sf.write(str(audio_path), np.zeros(160, dtype=np.float32), 16000)
    calls: list[object] = []

    class FakeAnnotation:
        def itertracks(self, yield_label: bool):
            assert yield_label is True
            segment = type("Segment", (), {"start": 0.0, "end": 1.0})()
            yield segment, None, "SPEAKER_00"

    class FakePipeline:
        def __call__(self, audio_input, **kwargs):
            calls.append(audio_input)
            calls.append(kwargs)
            return FakeAnnotation()

    class FakeTensor:
        def unsqueeze(self, dim):
            assert dim == 0
            return self

    fake_torch = type("FakeTorch", (), {"from_numpy": lambda self, value: FakeTensor()})()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    manager = DiarizationModelManager(DiarizationSettings(backend="pyannote"), hf_token="token")
    manager._pipeline = FakePipeline()

    result = manager.diarize(audio_path)

    assert isinstance(calls[0], dict)
    assert callable(calls[1].pop("hook"))
    assert calls[1] == {}
    assert result == [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]


def test_load_model_applies_configured_pyannote_batch_sizes(monkeypatch) -> None:
    events: list[tuple[str, object]] = []
    created: list[object] = []

    class FakePipeline:
        def __setattr__(self, name, value):
            if name in {"segmentation_batch_size", "embedding_batch_size"}:
                events.append((name, value))
            super().__setattr__(name, value)

        def to(self, device):
            events.append(("to", device))
            return self

    class FakePipelineFactory:
        @staticmethod
        def from_pretrained(model_name, token):
            assert model_name == "pyannote/speaker-diarization-community-1"
            assert token == "token"
            pipeline = FakePipeline()
            created.append(pipeline)
            return pipeline

    fake_pyannote = types.ModuleType("pyannote")
    fake_audio = types.ModuleType("pyannote.audio")
    fake_audio.Pipeline = FakePipelineFactory
    fake_pyannote.audio = fake_audio
    monkeypatch.setitem(sys.modules, "pyannote", fake_pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_audio)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(device=lambda value: f"device:{value}"),
    )

    manager = DiarizationModelManager(
        DiarizationSettings(
            backend="pyannote",
            device="cuda",
            segmentation_batch_size=128,
            embedding_batch_size=64,
        ),
        hf_token="token",
    )

    status = manager.load_model()

    assert status["loaded"] is True
    assert status["segmentation_batch_size"] == 128
    assert status["embedding_batch_size"] == 64
    assert getattr(created[0], "segmentation_batch_size") == 128
    assert getattr(created[0], "embedding_batch_size") == 64
    assert events == [
        ("to", "device:cuda"),
        ("segmentation_batch_size", 128),
        ("embedding_batch_size", 64),
    ]


def test_process_isolated_diarization_manager_delegates_to_worker(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fake")

    class FakeWorker:
        def __init__(self) -> None:
            self.unloaded = False

        def diarization_status(self):
            raise AssertionError("status should not call the model worker")

        def _status(self):
            return {
                "loaded": False,
                "model_name": "pyannote/speaker-diarization-community-1",
                "device": "cuda",
                "idle_evict_minutes": None,
                "requires_hf_token": True,
            }

        def diarize(self, path):
            assert path == audio_path
            return [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]

        def diarize_regions(self, path, regions):
            assert path == audio_path
            assert regions == [{"start": 0.0, "end": 1.0}]
            return [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]

        def unload_diarization(self):
            self.unloaded = True
            return self._status()

    worker = FakeWorker()
    manager = DiarizationModelManager(
        DiarizationSettings(device="cuda"),
        hf_token="token",
        idle_evict_minutes=1,
        worker_client=worker,
    )

    assert manager.diarize(audio_path) == [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]
    assert manager.diarize_regions(audio_path, [{"start": 0.0, "end": 1.0}]) == [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}
    ]
    assert manager.status()["idle_evict_minutes"] == 1
    assert manager.status()["loaded"] is True
    manager.unload_model()
    assert worker.unloaded is True


def test_vad_region_helpers_use_child_speech_segments() -> None:
    regions = [
        {
            "start": 0.0,
            "end": 10.0,
            "segments": [(0.5, 1.0), (5.0, 6.0)],
        },
        {"start": 12.0, "end": 13.0},
    ]

    assert _speech_intervals_from_vad_regions(regions) == [
        (0.5, 1.0),
        (5.0, 6.0),
        (12.0, 13.0),
    ]


def test_compact_diarization_segments_map_back_to_original_timeline() -> None:
    mapped = _map_compact_diarization_to_original(
        [
            {"start": 0.2, "end": 0.5, "speaker": "SPEAKER_00"},
            {"start": 0.8, "end": 1.4, "speaker": "SPEAKER_01"},
        ],
        [
            {"compact_start": 0.0, "compact_end": 0.5, "original_start": 10.0},
            {"compact_start": 0.5, "compact_end": 1.5, "original_start": 20.0},
        ],
    )

    assert mapped == [
        {"start": 10.2, "end": 10.5, "speaker": "SPEAKER_00"},
        {"start": 20.3, "end": 20.9, "speaker": "SPEAKER_01"},
    ]


def test_diarize_regions_compacts_speech_once_and_remaps(monkeypatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    samples = np.zeros(10 * 16000, dtype=np.float32)
    sf.write(str(audio_path), samples, 16000)
    calls: list[object] = []

    manager = DiarizationModelManager(DiarizationSettings(backend="pyannote"), hf_token="token")

    class FakeAnnotation:
        def itertracks(self, yield_label: bool):
            assert yield_label is True
            segment = type("Segment", (), {"start": 0.25, "end": 0.75})()
            yield segment, None, "SPEAKER_00"

    class FakePipeline:
        def __call__(self, audio_input, **kwargs):
            calls.append(audio_input)
            calls.append(kwargs)
            return FakeAnnotation()

    class FakeTensor:
        def __init__(self, value):
            self.value = value

        def unsqueeze(self, dim):
            assert dim == 0
            return self

    fake_torch = types.SimpleNamespace(from_numpy=lambda value: FakeTensor(value))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    manager._pipeline = FakePipeline()

    segments = manager.diarize_regions(audio_path, [{"start": 3.0, "end": 4.0}])

    assert segments == [{"start": 3.25, "end": 3.75, "speaker": "SPEAKER_00"}]
    assert calls[0]["sample_rate"] == 16000
    assert calls[0]["waveform"].value.shape == (16000,)
    assert callable(calls[1].pop("hook"))
    assert calls[1] == {}


def test_diarize_regions_reuses_source_when_vad_covers_full_audio(
    monkeypatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "audio.wav"
    samples = np.zeros(10 * 16000, dtype=np.float32)
    sf.write(str(audio_path), samples, 16000)

    manager = DiarizationModelManager(DiarizationSettings(backend="pyannote"), hf_token="token")
    calls: list[Path] = []

    def fake_diarize(path):
        calls.append(path)
        return [{"start": 0.25, "end": 0.75, "speaker": "SPEAKER_00"}]

    def fail_write(*args, **kwargs) -> None:
        _ = args, kwargs
        raise AssertionError("full-file VAD interval should not be rewritten")

    monkeypatch.setattr(manager, "diarize", fake_diarize)
    monkeypatch.setattr(sf, "write", fail_write)

    segments = manager.diarize_regions(audio_path, [{"start": 0.0, "end": 10.0}])

    assert segments == [{"start": 0.25, "end": 0.75, "speaker": "SPEAKER_00"}]
    assert calls == [audio_path]


def _fake_speakrs_home(tmp_path: Path, script_body: str) -> Path:
    home = tmp_path / "speakrs"
    (home / "bin").mkdir(parents=True)
    binary = home / "bin" / "speakrs-diarize"
    binary.write_text("#!/bin/sh\n" + script_body)
    binary.chmod(0o755)
    return home


def test_speakrs_backend_runs_binary_and_parses_rttm(tmp_path: Path) -> None:
    home = _fake_speakrs_home(
        tmp_path,
        'test "$1" = cuda || exit 3\n'
        f'test "$2" = "{tmp_path}/speakrs/models" || exit 4\n'
        f'test "$ORT_DYLIB_PATH" = "{tmp_path}/speakrs/ort/lib/libonnxruntime.so" || exit 5\n'
        'echo "SPEAKER audio 1 0.500 1.250 <NA> <NA> SPEAKER_00 <NA> <NA>"\n'
        'echo "SPEAKER audio 1 2.000 0.500 <NA> <NA> SPEAKER_01 <NA> <NA>"\n',
    )
    manager = DiarizationModelManager(
        DiarizationSettings(backend="speakrs", device="cuda", speakrs_home=str(home)),
        hf_token=None,
    )

    assert manager.load_model()["requires_hf_token"] is False
    assert manager.diarize(tmp_path / "audio.wav") == [
        {"start": 0.5, "end": 1.75, "speaker": "SPEAKER_00"},
        {"start": 2.0, "end": 2.5, "speaker": "SPEAKER_01"},
    ]


def test_speakrs_backend_failure_raises_runtime_error(tmp_path: Path) -> None:
    home = _fake_speakrs_home(tmp_path, 'echo "no kernel image" >&2\nexit 1\n')
    manager = DiarizationModelManager(
        DiarizationSettings(backend="speakrs", device="cuda", speakrs_home=str(home)),
        hf_token=None,
    )

    with pytest.raises(RuntimeError, match="no kernel image"):
        manager.diarize(tmp_path / "audio.wav")


def test_speakrs_backend_timeout_raises_runtime_error(tmp_path: Path) -> None:
    home = _fake_speakrs_home(tmp_path, "sleep 5\n")
    manager = DiarizationModelManager(
        DiarizationSettings(
            backend="speakrs", device="cuda", speakrs_home=str(home), speakrs_timeout_seconds=0.2
        ),
        hf_token=None,
    )

    with pytest.raises(RuntimeError, match="timed out"):
        manager.diarize(tmp_path / "audio.wav")

def test_pyannote_embeddings_follow_annotation_labels_and_drop_nonfinite(monkeypatch, tmp_path):
    audio_path = tmp_path / "audio.wav"
    sf.write(audio_path, np.zeros(16000, dtype=np.float32), 16000)

    class Annotation:
        def labels(self):
            return ["SPEAKER_02", "SPEAKER_00"]

        def itertracks(self, yield_label):
            segment = types.SimpleNamespace(start=0.0, end=1.0)
            yield segment, None, "SPEAKER_02"

    class Pipeline:
        def __call__(self, audio, **kwargs):
            assert kwargs["return_embeddings"] is True
            return Annotation(), np.array([[0.1, 0.2], [np.nan, 0.3]])

    class Tensor:
        def unsqueeze(self, dim):
            return self

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(from_numpy=lambda x: Tensor()))
    manager = DiarizationModelManager(DiarizationSettings(backend="pyannote"), "token")
    manager._pipeline = Pipeline()
    segments, embeddings = manager.diarize(audio_path, return_embeddings=True)
    assert segments[0]["speaker"] == "SPEAKER_02"
    assert embeddings == {"SPEAKER_02": [0.1, 0.2]}


def test_speakrs_embeddings_parse_and_drop_nonfinite(tmp_path):
    home = _fake_speakrs_home(
        tmp_path,
        'test "$4" = --embeddings || exit 6\n'
        'echo "SPEAKER audio 1 0.0 1.0 <NA> <NA> SPEAKER_01 <NA> <NA>"\n'
        'echo "EMBEDDING SPEAKER_01 0.1 0.2"\n'
        'echo "EMBEDDING SPEAKER_02 NaN 0.3"\n',
    )
    manager = DiarizationModelManager(
        DiarizationSettings(backend="speakrs", device="cpu", speakrs_home=str(home)), None
    )
    segments, embeddings = manager.diarize(tmp_path / "audio.wav", return_embeddings=True)
    assert segments[0]["speaker"] == "SPEAKER_01"
    assert embeddings == {"SPEAKER_01": [0.1, 0.2]}

def test_compacted_vad_keeps_embedding_labels_and_original_times(monkeypatch, tmp_path):
    audio_path = tmp_path / "audio.wav"
    sf.write(audio_path, np.zeros(10 * 16000, dtype=np.float32), 16000)
    manager = DiarizationModelManager(DiarizationSettings(backend="pyannote"), "token")

    def fake_waveform(waveform, sample_rate, *, return_embeddings=False):
        assert sample_rate == 16000
        assert waveform.shape[0] == 16000
        assert return_embeddings is True
        return ([{"start": 0.25, "end": 0.75, "speaker": "SPEAKER_01"}],
                {"SPEAKER_01": [0.4, 0.5]})

    monkeypatch.setattr(manager, "_diarize_waveform", fake_waveform)
    segments, embeddings = manager.diarize_regions(
        audio_path, [{"start": 3.0, "end": 4.0}], return_embeddings=True
    )
    assert segments == [{"start": 3.25, "end": 3.75, "speaker": "SPEAKER_01"}]
    assert embeddings == {"SPEAKER_01": [0.4, 0.5]}


def test_worker_diarization_embeddings_are_forwarded(tmp_path):
    class FakeWorker:
        def diarize(self, path, *, return_embeddings=False):
            assert return_embeddings
            return ([{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}],
                    {"SPEAKER_00": [0.2]})

    manager = DiarizationModelManager(
        DiarizationSettings(backend="pyannote"), None, worker_client=FakeWorker()
    )
    segments, embeddings = manager.diarize(tmp_path / "audio.wav", return_embeddings=True)
    assert segments[0]["speaker"] in embeddings


def test_pyannote4_diarize_output_avoids_return_embeddings_kwarg_and_drops_zero_centroids(
    monkeypatch, tmp_path
):
    audio_path = tmp_path / "audio.wav"
    sf.write(audio_path, np.zeros(16000, dtype=np.float32), 16000)
    seen_kwargs = []

    class Annotation:
        def labels(self):
            return ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]

        def itertracks(self, yield_label):
            yield types.SimpleNamespace(start=0.0, end=0.5), None, "SPEAKER_00"
            yield types.SimpleNamespace(start=0.5, end=0.8), None, "SPEAKER_01"
            yield types.SimpleNamespace(start=0.8, end=1.0), None, "SPEAKER_02"

    class FakeCudaVector:
        def __init__(self, values):
            self._values = np.array(values, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._values

    class PipelineV4:
        def apply(self, file, hook=None, **kwargs):
            seen_kwargs.append(kwargs)
            return types.SimpleNamespace(
                speaker_diarization=Annotation(),
                speaker_embeddings=[
                    FakeCudaVector([0.25, -0.5]),
                    FakeCudaVector([0.0, 0.0]),
                    FakeCudaVector([float("inf"), 0.1]),
                ],
            )

        def __call__(self, file, **kwargs):
            return self.apply(file, **kwargs)

    class Tensor:
        def unsqueeze(self, dim):
            return self

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(from_numpy=lambda x: Tensor()))
    manager = DiarizationModelManager(DiarizationSettings(backend="pyannote"), "token")
    manager._pipeline = PipelineV4()
    segments, embeddings = manager.diarize(audio_path, return_embeddings=True)
    assert seen_kwargs == [{}]
    assert [s["speaker"] for s in segments] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    assert embeddings == {"SPEAKER_00": [0.25, -0.5]}


def test_speakrs_default_omits_embeddings_flag_and_returns_list(tmp_path):
    home = _fake_speakrs_home(
        tmp_path,
        'test "$#" -eq 3 || exit 7\n'
        'echo "SPEAKER audio 1 0.0 1.0 <NA> <NA> SPEAKER_00 <NA> <NA>"\n',
    )
    manager = DiarizationModelManager(
        DiarizationSettings(backend="speakrs", device="cpu", speakrs_home=str(home)), None
    )
    segments = manager.diarize(tmp_path / "audio.wav")
    assert segments == [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]


def test_compacted_vad_filters_orphan_embeddings_and_handles_empty_regions(monkeypatch, tmp_path):
    audio_path = tmp_path / "audio.wav"
    sf.write(audio_path, np.zeros(10 * 16000, dtype=np.float32), 16000)
    manager = DiarizationModelManager(DiarizationSettings(backend="pyannote"), "token")

    assert manager.diarize_regions(audio_path, [], return_embeddings=True) == ([], {})

    def fake_waveform(waveform, sample_rate, *, return_embeddings=False):
        return (
            [
                {"start": 0.25, "end": 0.75, "speaker": "SPEAKER_01"},
                {"start": 5.0, "end": 6.0, "speaker": "SPEAKER_99"},
            ],
            {"SPEAKER_01": [0.4, 0.5], "SPEAKER_99": [0.9, 0.1]},
        )

    monkeypatch.setattr(manager, "_diarize_waveform", fake_waveform)
    segments, embeddings = manager.diarize_regions(
        audio_path, [{"start": 3.0, "end": 4.0}], return_embeddings=True
    )
    assert segments == [{"start": 3.25, "end": 3.75, "speaker": "SPEAKER_01"}]
    assert embeddings == {"SPEAKER_01": [0.4, 0.5]}


def test_worker_diarize_regions_embeddings_are_forwarded(tmp_path):
    class FakeWorker:
        def diarize_regions(self, path, regions, *, return_embeddings=False):
            assert return_embeddings is True
            assert regions == [{"start": 1.0, "end": 2.0}]
            return (
                [{"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00"}],
                {"SPEAKER_00": [0.2]},
            )

    manager = DiarizationModelManager(
        DiarizationSettings(backend="pyannote"), None, worker_client=FakeWorker()
    )
    segments, embeddings = manager.diarize_regions(
        tmp_path / "audio.wav",
        [{"start": 1.0, "end": 2.0}],
        return_embeddings=True,
    )
    assert segments[0]["speaker"] in embeddings
