"""Silero VAD v5 on onnxruntime, without LiveKit.

The model file (``models/silero_vad.onnx``, MIT, https://github.com/snakers4/silero-vad) ships in
the package, so the speech gate needs no network and no LiveKit install. The call is the same as
the LiveKit plugin's ``OnnxModel`` it replaces: 512 samples at 16 kHz with the last 64 of the
previous window in front, the recurrent state carried from call to call.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL = Path(__file__).parent / "models" / "silero_vad.onnx"
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64


class SileroVad:
    """Speech probability of one 32 ms window of 16 kHz float audio."""

    def __init__(self, path: Path = MODEL) -> None:  # pragma: no cover - loads the model
        import onnxruntime as ort  # type: ignore[import-untyped]

        options = ort.SessionOptions()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"], sess_options=options
        )
        self._rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._input = np.zeros((1, CONTEXT_SAMPLES + WINDOW_SAMPLES), dtype=np.float32)

    def reset(self) -> None:  # pragma: no cover - needs the model
        self._state.fill(0)
        self._input.fill(0)

    def __call__(self, window: np.ndarray) -> float:  # pragma: no cover - runs the model
        self._input[:, :CONTEXT_SAMPLES] = self._input[:, -CONTEXT_SAMPLES:]
        self._input[:, CONTEXT_SAMPLES:] = window
        out, self._state = self._session.run(
            None, {"input": self._input, "state": self._state, "sr": self._rate}
        )
        return float(np.asarray(out).item())
