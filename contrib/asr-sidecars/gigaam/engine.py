"""Streaming engine for the GigaAM sidecar: one dictation stream's state.

Feeds PCM packets to a `GigaAMStreaming` model (`v4_rnnt` streaming) and uses
the GigaAM VAD to decide when an utterance has ended. Speech gates itself on
a cheap RMS level first; the VAD runs on a trailing window of the utterance
only, so a long dictation does not re-scan its whole history every tick.

The engine is transport-independent: `feed` takes one PCM packet and returns
the events to send, `flush` ends the utterance. `server.py` wires it to a
WebSocket; tests drive it directly with fake models.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("gigaam-sidecar.engine")

SAMPLE_RATE = 16_000

# RMS (dBFS) below which a packet is silence for the speech-start gate.
RMS_SPEECH_DBFS = -40.0
# Audio kept before the first speech packet, so word onsets survive the gate.
PREROLL_MS = 300
# How often the VAD scans trailing audio for the utterance-end decision.
VAD_TICK_MS = 200
# How much trailing audio the VAD scans for the utterance-end decision.
VAD_WINDOW_MS = 4_000
# Minimum speech before an utterance may be finalized at all.
MIN_SPEECH_MS = 300


class StreamEngine:
    def __init__(
        self,
        stream: Any,
        vad: Any,
        *,
        utterance_silence_ms: int = 480,
        speech_threshold: float = 0.5,
        silence_threshold: float = 0.35,
    ) -> None:
        """`stream` is a `GigaAMStreaming`; `vad` a GigaAM VAD model (or any
        object with `speech_probs(audio) -> probabilities` and `step_sec`)."""
        self.stream = stream
        self.vad = vad
        self.utterance_silence_ms = utterance_silence_ms
        self.speech_threshold = speech_threshold
        self.silence_threshold = silence_threshold

        self.preroll = np.zeros(0, dtype=np.float32)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.recent = np.zeros(0, dtype=np.float32)
        self.published = ""
        self.speech_seen = False
        self.speech_ms = 0
        self.since_vad_ms = 0.0
        self.finished = False
        try:
            self.step_sec = float(vad.step_sec)
        except AttributeError:
            self.step_sec = 0.04

    # -- state ----------------------------------------------------------

    def reset(self) -> None:
        self.stream.reset_state()
        self.preroll = np.zeros(0, dtype=np.float32)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.recent = np.zeros(0, dtype=np.float32)
        self.published = ""
        self.speech_seen = False
        self.speech_ms = 0
        self.since_vad_ms = 0.0
        self.finished = False

    # -- ingest ---------------------------------------------------------

    def feed(self, pcm: bytes | bytearray | memoryview) -> list[dict[str, Any]]:
        """Consume one little-endian i16 PCM packet, return events to send."""
        if self.finished:
            return []
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32_768.0
        events: list[dict[str, Any]] = []
        rms_dbfs = _rms_dbfs(samples)

        if not self.speech_seen:
            self.preroll = _append(self.preroll, samples, PREROLL_MS * SAMPLE_RATE / 1000)
            if rms_dbfs < RMS_SPEECH_DBFS:
                return events
            self.speech_seen = True
            self.buffer = self.preroll
            self.preroll = np.zeros(0, dtype=np.float32)
            events.append({"type": "speech_start"})

        self.buffer = np.concatenate((self.buffer, samples))
        self.recent = _append(self.recent, samples, VAD_WINDOW_MS * SAMPLE_RATE / 1000)
        self.speech_ms += len(samples) * 1000 / SAMPLE_RATE
        self.since_vad_ms += len(samples) * 1000 / SAMPLE_RATE
        events.extend(self._decode_new_audio())
        if self.since_vad_ms >= VAD_TICK_MS:
            self.since_vad_ms = 0.0
            events.extend(self._vad_tick())
        return events

    def flush(self) -> dict[str, Any]:
        """End the utterance now: publish whatever the decoder still holds."""
        text = self._collect_delta()
        self.finished = True
        return {"type": "final", "text": text}

    # -- internals ------------------------------------------------------

    def _decode_new_audio(self) -> list[dict[str, Any]]:
        import torch  # noqa: PLC0415 - the engine may be used without torch

        if self.buffer.size == 0:
            return []
        waveform = torch.from_numpy(self.buffer)
        self.buffer = np.zeros(0, dtype=np.float32)
        result = self.stream.transcribe_partial(waveform)
        text = self._delta_text(result)
        if not text:
            return []
        self.published += text
        return [{"type": "partial", "text": self.published}]

    def _vad_tick(self) -> list[dict[str, Any]]:
        # Endpointing scans a trailing window only, and only once speech has
        # been going long enough to end.
        if self.speech_ms < MIN_SPEECH_MS or self.recent.size == 0:
            return []
        silence_ms = self._trailing_silence_ms(self.recent)
        if silence_ms < self.utterance_silence_ms:
            return []
        text = self._collect_delta()
        final = [{"type": "final", "text": text}] if text else []
        self.reset()
        return final

    def _trailing_silence_ms(self, audio: np.ndarray) -> float:
        import torch  # noqa: PLC0415

        if audio.size == 0:
            return 0.0
        probs = np.asarray(
            self.vad.speech_probs(torch.from_numpy(audio)), dtype=np.float32
        )
        steps = 0
        for prob in probs[::-1]:
            if prob >= self.silence_threshold:
                break
            steps += 1
        return steps * self.step_sec * 1000

    def _delta_text(self, result: Any) -> str:
        if isinstance(result, dict):
            result = result.get("e2e", next(iter(result.values()), None))
        if result is None:
            return ""
        return str(getattr(result, "text", ""))

    def _collect_delta(self) -> str:
        try:
            result = self.stream.flush()
        except Exception:  # noqa: BLE001 - a broken stream still ends cleanly
            logger.exception("stream flush failed")
            result = None
        text = self._delta_text(result)
        full = self.published + text
        self.published = full
        return full.strip()


def _rms_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples))))
    return 20.0 * np.log10(max(rms, 1e-9))


def _append(current: np.ndarray, samples: np.ndarray, max_samples: float) -> np.ndarray:
    combined = np.concatenate((current, samples))
    keep = int(max_samples)
    return combined[-keep:] if combined.size > keep else combined
