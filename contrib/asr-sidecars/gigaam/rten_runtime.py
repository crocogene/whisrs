"""RTen-backed runtime for the GigaAM sidecar.

Runs the exported ONNX graphs (`export_onnx.py` output) through RTen — a
pure-Rust ONNX engine with self-contained wheels — instead of onnxruntime,
which many distributions do not package. Torch stays installed for the mel
preprocessor only: inference, including the streaming encoder steps and the
RNNT decode, happens in rten.

`load_onnx(..., session_factory=...)` and `OnnxGigaAMStreaming` are gigaam's
own code; this module only adapts the pieces around them to the shapes
`server.py` and `engine.py` expect (gigaam model objects on the torch path).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from rten_session import ensure_ort_shim, rten_session_factory

logger = logging.getLogger("gigaam-sidecar.rten")

SAMPLE_RATE = 16_000


class RtenVad:
    """The VAD graph through rten, with the torch VAD model's interface."""

    def __init__(self, sessions: list[Any], cfg: Any, preprocessor: Any) -> None:
        self.session = sessions[0]
        self.cfg = cfg
        self.preprocessor = preprocessor
        self.step_sec = (
            cfg.encoder.subsampling_factor * preprocessor.hop_length / SAMPLE_RATE
        )

    def speech_probs(self, audio: Any) -> Any:
        import torch  # noqa: PLC0415

        from gigaam.vad_utils import speech_probabilities

        def forward(features: Any, lengths: Any) -> Any:
            values = [features.numpy(), lengths.cpu().numpy().astype(np.int64)]
            names = [node.name for node in self.session.get_inputs()]
            output = self.session.run(None, dict(zip(names, values)))[0]
            return torch.from_numpy(output)

        return speech_probabilities(audio, self.preprocessor, forward, 32, self.cfg)


class RtenRuntime:
    """Loads the exported graphs once; builds per-stream wrappers on demand."""

    def __init__(self, onnx_dir: str, device_obj: Any) -> None:
        ensure_ort_shim()
        import hydra  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from gigaam.onnx_utils import load_onnx
        from gigaam.preprocess import FeatureExtractor

        del device_obj  # rten is CPU-only; the preprocessor runs on CPU too

        directory = Path(onnx_dir)
        manifest_path = directory / "streaming.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"{manifest_path} not found: run export_onnx.py first"
            )
        import json  # noqa: PLC0415

        manifest = json.loads(manifest_path.read_text())
        self.manifest = manifest
        self.model_name = manifest["model_name"]
        logger.info("loading rten graphs from %s (%s)", directory, self.model_name)
        self.sessions, self.cfg = load_onnx(
            directory, self.model_name, session_factory=rten_session_factory
        )
        self.vad_sessions, self.vad_cfg = load_onnx(
            directory, "vad", session_factory=rten_session_factory
        )
        self.preprocessor = hydra.utils.instantiate(self.cfg.preprocessor)
        self.vad_preprocessor = FeatureExtractor(
            **{k: v for k, v in self.vad_cfg["preprocessor"].items() if k != "_target_"}
        )

    # -- batch -----------------------------------------------------------

    def _decode_segments(self, segments: list[Any]) -> dict[str, list[str]]:
        from gigaam.onnx_utils import infer_onnx

        texts: Any = infer_onnx(
            segments if segments else [np.zeros(1, dtype=np.float32)],
            self.cfg,
            self.sessions,
            progress=False,
        )
        if not isinstance(texts, dict):  # single-head export
            texts = {"": texts}
        return texts

    def transcribe(
        self,
        audio_path: Path,
        vad_segments: Optional[list[tuple[Any, tuple[float, float]]]],
    ) -> dict[str, Any]:
        """Batch decode: VAD segments with boundaries, else the whole file.

        Returns `{head: LongformTranscriptionResult}` when `vad_segments`
        is given, `{head: TranscriptionResult}` otherwise — the shapes the
        torch models return, so `server.py` shapes responses identically.
        Word timings are not computed on the rten path yet.
        """
        import torch  # noqa: PLC0415
        from gigaam.types import LongformTranscriptionResult, Segment, TranscriptionResult

        if vad_segments is None:
            audio, _ = _load(audio_path)
            texts = self._decode_segments([torch.from_numpy(audio)])
            return {
                head: TranscriptionResult(text=items[0], words=None)
                for head, items in texts.items()
            }
        # segment_audio_file returns torch tensors; keep them as they are.
        audio = [part for part, _ in vad_segments]
        texts = self._decode_segments(audio)
        return {
            head: LongformTranscriptionResult(
                segments=[
                    Segment(
                        text=text,
                        start=round(start, 3),
                        end=round(end, 3),
                        words=None,
                    )
                    for text, (_, (start, end)) in zip(items, vad_segments)
                ]
            )
            for head, items in texts.items()
        }

    # -- streaming -------------------------------------------------------

    def vad(self) -> RtenVad:
        return RtenVad(self.vad_sessions, self.vad_cfg, self.vad_preprocessor)

    def stream(self) -> Any:
        from gigaam.onnx_utils import OnnxGigaAMStreaming

        return OnnxGigaAMStreaming(self.cfg, self.sessions)


def _load(audio_path: Path) -> tuple[np.ndarray, Any]:
    import torch  # noqa: PLC0415

    from gigaam.preprocess import load_audio

    return load_audio(str(audio_path)).numpy(), None
