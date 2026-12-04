"""Whisper's log-mel input features in numpy, for Smart Turn.

The same numbers as ``transformers.WhisperFeatureExtractor(chunk_length=8)`` with
``do_normalize=True`` (tests/test_local_whisper_features.py compares the two when transformers is
installed), without importing transformers: it took about 3 s to load and pulled in a large
dependency for one function.

Steps: zero-mean unit-variance waveform, a centred 400-point periodic Hann STFT with a 160-sample
hop (reflect padding), power spectrum, 80 Slaney mel filters from 0 to 8 kHz, log10 clamped to
8 below the peak, then ``(x + 4) / 4``.
"""

from __future__ import annotations

import functools

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
N_MELS = 80


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:  # Slaney: linear below 1 kHz, log above
    mel = 3.0 * hz / 200.0
    log_part = hz >= 1000.0
    mel[log_part] = 15.0 + np.log(hz[log_part] / 1000.0) * (27.0 / np.log(6.4))
    return mel


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    hz = 200.0 * mel / 3.0
    log_part = mel >= 15.0
    hz[log_part] = 1000.0 * np.exp(np.log(6.4) / 27.0 * (mel[log_part] - 15.0))
    return hz


@functools.cache
def mel_filters() -> np.ndarray:
    """(201, 80) triangular filters, Slaney scale and area normalisation."""
    fft_hz = np.linspace(0, SAMPLE_RATE // 2, 1 + N_FFT // 2)
    edges = np.array([0.0, SAMPLE_RATE / 2.0])
    low, high = _hz_to_mel(edges.copy())
    mel_points = np.linspace(low, high, N_MELS + 2)
    hz_points = _mel_to_hz(mel_points.copy())
    gaps = np.diff(hz_points)
    slopes = hz_points[np.newaxis, :] - fft_hz[:, np.newaxis]
    down = -slopes[:, :-2] / gaps[:-1]
    up = slopes[:, 2:] / gaps[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    filters *= 2.0 / (hz_points[2 : N_MELS + 2] - hz_points[:N_MELS])
    return np.asarray(filters, dtype=np.float64)


@functools.cache
def _window() -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic Hann


def log_mel(samples: np.ndarray) -> np.ndarray:
    """(1, 80, frames) float32 features of 16 kHz float audio, already padded to its length."""
    audio = np.asarray(samples, dtype=np.float64)
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    padded = np.pad(audio, N_FFT // 2, mode="reflect")
    frames = 1 + (len(padded) - N_FFT) // HOP
    index = np.arange(N_FFT)[np.newaxis, :] + HOP * np.arange(frames)[:, np.newaxis]
    spectrum = np.fft.rfft(padded[index] * _window(), axis=1)
    power = np.abs(spectrum) ** 2  # (frames, 201)
    mel = power @ mel_filters()  # (frames, 80)
    log = np.log10(np.maximum(mel, 1e-10)).T[:, :-1]  # Whisper drops the last frame
    log = np.maximum(log, log.max() - 8.0)
    features: np.ndarray = ((log + 4.0) / 4.0).astype(np.float32)[np.newaxis]
    return features
