"""Smart Turn's inputs without transformers, and its model fetched once and checked."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from cadence.local import turn_end
from cadence.local.whisper_features import log_mel, mel_filters


def _speech_like(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * 16000)
    envelope = 1 + np.sin(np.arange(n) / 230)
    audio = (rng.normal(0, 0.1, n) * envelope).astype(np.float32)
    return np.concatenate([np.zeros(turn_end.MAX_SAMPLES - n, np.float32), audio])


def test_features_have_whisper_shape_and_range() -> None:
    features = log_mel(_speech_like(3))
    assert features.shape == (1, 80, 800)
    assert features.dtype == np.float32
    assert features.max() - features.min() <= 2.0 + 1e-6  # clamped to 8 decades, divided by 4
    assert mel_filters().shape == (201, 80)


def test_features_match_transformers() -> None:
    transformers = pytest.importorskip("transformers")
    extractor = transformers.WhisperFeatureExtractor(chunk_length=8)
    for seconds, seed in ((8, 1), (2.5, 2), (0.4, 3)):
        audio = _speech_like(seconds, seed)
        expected = extractor(
            audio,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=turn_end.MAX_SAMPLES,
            truncation=True,
            do_normalize=True,
        ).input_features
        assert np.abs(expected - log_mel(audio)).max() < 1e-4


def _point_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    target = tmp_path / "cache" / turn_end.MODEL_NAME
    monkeypatch.setenv("CADENCE_SMART_TURN", str(target))
    return target


def test_fetch_model_keeps_a_download_that_matches_the_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"model bytes"
    source = tmp_path / "remote.onnx"
    source.write_bytes(payload)
    monkeypatch.setattr(turn_end, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    target = _point_cache(monkeypatch, tmp_path)
    assert not turn_end.available()
    assert turn_end.fetch_model(source.as_uri()) == target
    assert target.read_bytes() == payload
    assert turn_end.available()
    source.unlink()  # a second call reads the cache, not the network
    assert turn_end.fetch_model(source.as_uri()) == target


def test_a_cached_model_that_no_longer_matches_is_fetched_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"model bytes"
    source = tmp_path / "remote.onnx"
    source.write_bytes(payload)
    monkeypatch.setattr(turn_end, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(turn_end, "CACHE", tmp_path / "cache")
    target = _point_cache(monkeypatch, tmp_path)
    target.parent.mkdir()
    target.write_bytes(b"cut short")
    assert turn_end.fetch_model(source.as_uri()) == target
    assert target.read_bytes() == payload


def test_fetch_model_refuses_a_download_that_does_not_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "remote.onnx"
    source.write_bytes(b"something else")
    target = _point_cache(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="sha256"):
        turn_end.fetch_model(source.as_uri())
    assert not target.exists()
    assert list(target.parent.iterdir()) == []
