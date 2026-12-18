from __future__ import annotations

from parakeetx_api_server.services.response_formatters import as_json, as_srt, as_text, as_verbose_json, as_vtt


def _payload():
    return {
        "text": "hello world",
        "language": "en",
        "model": "nvidia/parakeet-tdt-0.6b-v2",
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 1.2,
                "text": "hello world",
                "speaker": "SPEAKER_00",
            }
        ],
        "words": [
            {
                "word": "hello",
                "start": 0.0,
                "end": 0.5,
                "confidence": 0.91,
                "speaker": "SPEAKER_00",
            }
        ],
        "diarization": [{"start": 0.0, "end": 1.2, "speaker": "SPEAKER_00"}],
        "vad": [{"start": 0.0, "end": 1.2}],
    }


def test_verbose_json_contains_diarization_and_speakers():
    verbose = as_verbose_json(_payload())
    assert verbose["segments"][0]["speaker"] == "SPEAKER_00"
    assert verbose["words"][0]["speaker"] == "SPEAKER_00"
    assert verbose["diarization"][0]["speaker"] == "SPEAKER_00"
    assert verbose["vad"] == [{"start": 0.0, "end": 1.2}]


def test_verbose_json_matches_whisperx_word_timestamp_shape():
    verbose = as_verbose_json(_payload())

    assert verbose["word_segments"] == [
        {
            "word": "hello",
            "start": 0.0,
            "end": 0.5,
            "score": 0.91,
            "speaker": "SPEAKER_00",
        }
    ]
    assert verbose["words"] == verbose["word_segments"]
    assert verbose["segments"][0]["words"] == verbose["word_segments"]


def test_srt_and_vtt_prefix_speaker_labels():
    srt = as_srt(_payload())
    vtt = as_vtt(_payload())

    assert "[SPEAKER_00] hello world" in srt
    assert "WEBVTT" in vtt
    assert "[SPEAKER_00] hello world" in vtt


def _gap_payload():
    return {
        "text": "my brother's a huge fucking. Loser",
        "segments": [
            {"id": 0, "start": 478.2, "end": 479.8, "text": "my brother's a huge fucking."},
            {"id": 1, "start": 480.2, "end": 486.1, "text": "Loser"},
        ],
        "words": [
            {"word": "huge", "start": 479.36, "end": 479.76},
            {"word": "fucking", "start": 479.8, "end": 480.08},
            {"word": "Loser", "start": 480.08, "end": 480.48},
        ],
    }


def test_verbose_json_keeps_words_that_fall_between_segments():
    segments = as_verbose_json(_gap_payload())["segments"]

    assert [w["word"] for w in segments[0]["words"]] == ["huge", "fucking"]
    assert [w["word"] for w in segments[1]["words"]] == ["Loser"]

def test_speaker_embeddings_only_appear_when_provided():
    payload = {
        "text": "hello",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hello", "speaker": "SPEAKER_00"}],
        "speaker_embeddings": {"SPEAKER_00": [0.1]},
        "speaker_embedding_model": "model",
    }
    assert as_json(payload) == {
        "text": "hello",
        "speaker_embeddings": {"SPEAKER_00": [0.1]},
        "speaker_embedding_model": "model",
    }
    verbose = as_verbose_json(payload)
    assert verbose["speaker_embeddings"] == {"SPEAKER_00": [0.1]}
    assert verbose["speaker_embedding_model"] == "model"

    plain_json = as_json({"text": "hello"})
    plain_verbose = as_verbose_json({"text": "hello"})
    assert plain_json == {"text": "hello"}
    assert "speaker_embeddings" not in plain_verbose
    assert "speaker_embedding_model" not in plain_verbose
    assert as_text(payload) == "hello"
    assert "speaker_embeddings" not in as_srt(payload)
    assert "speaker_embeddings" not in as_vtt(payload)
