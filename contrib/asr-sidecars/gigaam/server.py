#!/usr/bin/env python3
"""HTTP sidecar for GigaAM ASR (Sber's Salute Developers models).

The whisrs `asr-sidecar` backend posts audio to `/transcribe` as multipart
form data. This sidecar loads a GigaAM model once at startup — `v4_rnnt` by
default, with the GigaAM VAD model alongside it for long-form segmentation —
and returns a plain transcript as JSON, or an OpenAI-style `verbose_json`
body with segments and word timings for recordings.

Batch mode runs the full-context model: under 30 s of audio is decoded
whole, longer audio is segmented by the GigaAM VAD (`transcribe_longform`).
With `--no-vad` the VAD pass is skipped and requests over 30 s are refused.

The dual-head models (`v4_rnnt`, `multilingual_v2_rnnt`) decode two texts:
`e2e` (punctuated, capitalized) and `raw` (verbatim). `--head` picks which
one a transcript is served from; `e2e` suits dictation.

torch and gigaam are imported lazily, so importing this module for tests
does not need them installed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket

from engine import StreamEngine

logger = logging.getLogger("gigaam-sidecar")

DEFAULT_MODEL = "v4_rnnt"
DEFAULT_PORT = 8767

# The short spellings gigaam itself accepts for its final models, mapped to
# the names `load_model` reports on the checkpoint configs.
MODEL_ALIASES = {
    "rnnt": "v4_rnnt",
    "e2e_rnnt": "v4_rnnt",
    "ctc": "v4_ctc",
    "multilingual_rnnt": "multilingual_v2_rnnt",
    "multilingual_v2": "multilingual_v2_rnnt",
}


def canonical_model_name(name: str) -> str:
    return MODEL_ALIASES.get(name.strip(), name.strip())


class GigaamSidecar:
    def __init__(
        self,
        model_name: str,
        device: str,
        head: str,
        vad: bool,
        batch_size: int,
        download_root: Optional[str],
        future_context_ms: Optional[int] = None,
        utterance_silence_ms: int = 480,
        runtime: str = "torch",
        onnx_dir: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.head = head
        self.vad = vad
        self.batch_size = batch_size
        self.future_context_ms = future_context_ms
        self.utterance_silence_ms = utterance_silence_ms
        self.runtime = runtime
        self.rten: Optional[Any] = None

        if runtime == "rten":
            self._init_rten(onnx_dir)
            return

        import torch  # noqa: PLC0415 - deferred so tests can import the module

        import gigaam  # noqa: PLC0415

        self.gigaam = gigaam

        device_obj = torch.device(device or "cpu")
        self.asr = gigaam.load_model(
            model_name,
            device=device_obj,
            download_root=download_root,
        )
        # Streaming shares the batch model's weights (the encoder is
        # stateless in eval mode; per-stream state lives in a thin
        # `GigaAMStreaming` wrapper), so one copy of the checkpoints serves
        # both endpoints. Each stream gets its own wrapper for isolation.
        self.vad_model: Optional[Any] = None
        if vad:
            self.vad_model = gigaam.load_model(
                "vad", device=device_obj, download_root=download_root
            )
        self.heads = sorted(getattr(self.asr, "heads", {}).keys()) or None
        if self.heads and head not in self.heads:
            raise ValueError(
                f"model {model_name} has heads {self.heads}, not '{head}'"
            )

    def _init_rten(self, onnx_dir: Optional[str]) -> None:
        if not onnx_dir:
            raise ValueError("--runtime rten needs --onnx-dir (export_onnx.py output)")
        from rten_runtime import RtenRuntime

        self.rten = RtenRuntime(onnx_dir, None)
        exported = self.rten.model_name
        if not exported.startswith(self.model_name):
            logger.warning(
                "onnx dir holds %s but the sidecar serves %s; /transcribe model "
                "checks will refuse requests for %s",
                exported,
                self.model_name,
                self.model_name,
            )
        # The exported graphs carry a fixed context; the streaming flag above
        # does not apply to them.
        self.future_context_ms = self.rten.manifest.get("future_context_ms")
        heads = self.rten.cfg.get("heads")
        self.heads = sorted(heads.keys()) if heads else None
        if self.heads and self.head not in self.heads:
            raise ValueError(
                f"exported model has heads {self.heads}, not '{self.head}'"
            )

    @property
    def language_aware(self) -> bool:
        # Only the dual-head models' `transcribe` takes a `language` argument;
        # `transcribe_longform` accepts one for every model.
        return self.heads is not None

    def make_stream_engine(self) -> StreamEngine:
        """A fresh `StreamEngine` for one live stream, sharing the models."""
        if self.runtime == "rten":
            if not self.vad:
                raise HTTPException(
                    status_code=400,
                    detail="the sidecar runs with --no-vad; streaming needs the VAD",
                )
            return StreamEngine(
                self.rten.stream(),
                self.rten.vad(),
                utterance_silence_ms=self.utterance_silence_ms,
            )
        if self.vad_model is None:
            raise HTTPException(
                status_code=400,
                detail="the sidecar runs with --no-vad; streaming needs the VAD",
            )
        stream = self.gigaam.GigaAMStreaming(
            self.asr, self.future_context_ms, None, False
        )
        return StreamEngine(
            stream,
            self.vad_model,
            utterance_silence_ms=self.utterance_silence_ms,
        )

    def transcribe(
        self, audio_path: Path, language: Optional[str], word_timestamps: bool = False
    ) -> Any:
        """Return a `TranscriptionResult` or `LongformTranscriptionResult`."""
        lang = (language or "").strip() or None
        try:
            if self.runtime == "rten":
                return self._transcribe_rten(audio_path)
            if self.vad:
                # The VAD model loads (and is cached) inside gigaam on first
                # use; long form covers audio of any length.
                return self.asr.transcribe_longform(
                    str(audio_path),
                    word_timestamps=word_timestamps,
                    fr_batch_size=self.batch_size,
                    language=lang,
                )
            try:
                if self.language_aware:
                    return self.asr.transcribe(
                        str(audio_path),
                        word_timestamps=word_timestamps,
                        language=lang,
                    )
                return self.asr.transcribe(
                    str(audio_path), word_timestamps=word_timestamps
                )
            except ValueError as exc:
                if "Too long" not in str(exc):
                    raise
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "audio longer than 30 s needs the VAD long-form path; "
                        "run the sidecar without --no-vad"
                    ),
                ) from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as a 500 detail
            logger.exception("transcription of %s failed", audio_path)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def _transcribe_rten(self, audio_path: Path) -> Any:
        """Batch decode through rten: VAD segments, else the whole file.

        Word timings are a torch-path feature for now; recordings still get
        per-segment timings, which is what places their text.
        """
        from gigaam.vad_utils import segment_audio_file

        vad_segments = None
        if self.vad:
            segments, boundaries = segment_audio_file(
                str(audio_path),
                16000,
                vad=lambda audio: self.rten.vad().speech_probs(audio).numpy(),
            )
            vad_segments = list(zip(segments, boundaries))
        return self.rten.transcribe(audio_path, vad_segments)


def pick_head(result: Any, head: str) -> Any:
    """The chosen head's result of a dual-head decode, or the result itself."""
    if isinstance(result, dict):
        if head not in result:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"model decoded heads {sorted(result.keys())}, but --head is {head}"
                ),
            )
        return result[head]
    return result


def _result_parts(result: Any) -> tuple[str, Optional[list[dict]], Optional[list[dict]]]:
    """Normalize a result into (text, segments, words) with JSON-ready values."""
    text = str(getattr(result, "text", "")).strip()
    segments: Optional[list[dict]] = None
    if hasattr(result, "segments"):
        segments = [
            {
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": segment.text,
            }
            for segment in result.segments
        ]
    words: Optional[list[dict]] = None
    raw_words = getattr(result, "words", None)
    if raw_words:
        words = [
            {
                "word": word.text,
                "start": round(float(word.start), 3),
                "end": round(float(word.end), 3),
            }
            for word in raw_words
        ]
    return text, segments, words


def build_transcription_response(
    result: Any,
    head: str,
    response_format: Optional[str],
    granularities: Optional[list[str]],
) -> dict[str, Any]:
    """Shape a model result into the whisrs sidecar contract."""
    text, segments, words = _result_parts(pick_head(result, head))
    if response_format != "verbose_json":
        return {"text": text}
    body: dict[str, Any] = {"text": text}
    if segments is not None:
        body["segments"] = segments
    if granularities and "word" in granularities and words:
        body["words"] = words
    return body


def create_app(sidecar: GigaamSidecar) -> FastAPI:
    import asyncio  # noqa: PLC0415

    import anyio  # noqa: PLC0415

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.sidecar = sidecar
        yield

    app = FastAPI(title="whisrs GigaAM ASR sidecar", lifespan=lifespan)

    # Model inference serializes across connections: one shared encoder,
    # one GIL-bound Python at a time.
    infer_lock = asyncio.Lock()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": sidecar.model_name,
            "head": sidecar.head,
            "device": sidecar.device,
            "runtime": sidecar.runtime,
            "vad": sidecar.vad,
            "stream": sidecar.vad,
            "future_context_ms": sidecar.future_context_ms,
        }

    async def _run(func: Any, *args: Any) -> Any:
        async with infer_lock:
            return await anyio.to_thread.run_sync(func, *args)

    @app.websocket("/stream")
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        if not sidecar.vad:
            await websocket.close(code=1011, reason="sidecar runs with --no-vad")
            return
        engine = sidecar.make_stream_engine()
        await websocket.send_json(
            {
                "type": "ready",
                "model": sidecar.model_name,
                "future_context_ms": sidecar.future_context_ms,
                "utterance_silence_ms": sidecar.utterance_silence_ms,
            }
        )
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                events: list[dict[str, Any]] = []
                close = False
                if (data := message.get("bytes")) is not None:
                    events = await _run(engine.feed, data)
                elif (text := message.get("text")) is not None:
                    control = json.loads(text)
                    kind = control.get("type")
                    if kind in ("flush", "end"):
                        final = await _run(engine.flush)
                        # A fresh engine has nothing to publish.
                        events = [final] if final["text"] else []
                        close = kind == "end"
                    else:
                        events = [
                            {"type": "error", "message": f"unknown control {kind!r}"}
                        ]
                for event in events:
                    await websocket.send_json(event)
                if close:
                    await websocket.close()
                    return
        except Exception as exc:  # noqa: BLE001 - the client sees the reason
            logger.exception("stream failed")
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
                await websocket.close(code=1011)
            except Exception:  # noqa: BLE001 - socket may already be gone
                pass
        finally:
            engine.reset()

    @app.post("/transcribe")
    async def transcribe(
        file: UploadFile = File(...),
        model: str = Form(DEFAULT_MODEL),
        response_format: Optional[str] = Form(None),
        granularities: Optional[list[str]] = Form(
            None, alias="timestamp_granularities[]"
        ),
        language: Optional[str] = Form(None),
        hotwords: Optional[str] = Form(None),
        prompt: Optional[str] = Form(None),
    ) -> dict[str, Any]:
        if canonical_model_name(model) != sidecar.model_name:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"sidecar loaded {sidecar.model_name}, "
                    f"but request asked for {model}"
                ),
            )
        # GigaAM's RNNT decoder has no hotword biasing: the field is part of
        # the generic sidecar contract, but the model does not consume it.
        _ = hotwords or prompt

        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(await file.read())

        verbose = response_format == "verbose_json"
        try:
            result = sidecar.transcribe(tmp_path, language, word_timestamps=verbose)
        finally:
            tmp_path.unlink(missing_ok=True)

        return build_transcription_response(
            result, sidecar.head, "verbose_json" if verbose else None, granularities
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("GIGAAM_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("GIGAAM_PORT", str(DEFAULT_PORT)))
    )
    parser.add_argument(
        "--model",
        default=os.getenv("GIGAAM_MODEL", DEFAULT_MODEL),
        help="a gigaam model name (v4_rnnt, multilingual_v2_rnnt, v2_rnnt, ...) "
        "or a path to a fine-tuned .ckpt",
    )
    parser.add_argument(
        "--device",
        default=os.getenv("GIGAAM_DEVICE", "cpu"),
        help="torch device: cpu (default) or cuda:0",
    )
    parser.add_argument(
        "--head",
        default=os.getenv("GIGAAM_HEAD", "e2e"),
        help="which dual-head transcript to serve: e2e (punctuated, default) "
        "or raw (verbatim); ignored by single-head models",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        default=os.getenv("GIGAAM_VAD", "1") == "0",
        help="skip the GigaAM VAD long-form path (refuses audio over 30 s)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("GIGAAM_BATCH_SIZE", "16")),
        help="batch size for the long-form frame recognizer",
    )
    parser.add_argument(
        "--download-root",
        default=os.getenv("GIGAAM_DOWNLOAD_ROOT"),
        help="where gigaam stores checkpoints (default ~/.cache/gigaam)",
    )
    parser.add_argument(
        "--future-context-ms",
        type=int,
        default=int(os.getenv("GIGAAM_FUTURE_CONTEXT_MS", "320")),
        choices=[160, 320, 640],
        help="streaming lookahead the model trades latency for accuracy with "
        "(default 320; 160 is fastest, 640 most accurate)",
    )
    parser.add_argument(
        "--utterance-silence-ms",
        type=int,
        default=int(os.getenv("GIGAAM_UTTERANCE_SILENCE_MS", "480")),
        help="trailing VAD silence that ends one streamed utterance (default 480)",
    )
    parser.add_argument(
        "--runtime",
        choices=["torch", "rten"],
        default=os.getenv("GIGAAM_RUNTIME", "torch"),
        help="inference engine: torch (default) or rten over exported ONNX "
        "graphs (--onnx-dir); rten is a pure-Rust engine with self-contained "
        "wheels, for distros without onnxruntime",
    )
    parser.add_argument(
        "--onnx-dir",
        default=os.getenv("GIGAAM_ONNX_DIR"),
        help="export_onnx.py output directory, required by --runtime rten",
    )
    args = parser.parse_args()

    logging.basicConfig(level=os.getenv("GIGAAM_LOGLEVEL", "INFO").upper())

    import uvicorn  # noqa: PLC0415 - only needed to serve

    sidecar = GigaamSidecar(
        model_name=canonical_model_name(args.model),
        device=args.device,
        head=args.head,
        vad=not args.no_vad,
        batch_size=args.batch_size,
        download_root=args.download_root,
        future_context_ms=args.future_context_ms,
        utterance_silence_ms=args.utterance_silence_ms,
        runtime=args.runtime,
        onnx_dir=args.onnx_dir,
    )
    logger.info(
        "serving %s (head=%s, device=%s, runtime=%s, vad=%s, stream "
        "future_context=%sms) on %s:%d",
        sidecar.model_name,
        sidecar.head,
        sidecar.device,
        sidecar.runtime,
        sidecar.vad,
        sidecar.future_context_ms,
        args.host,
        args.port,
    )
    uvicorn.run(create_app(sidecar), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
