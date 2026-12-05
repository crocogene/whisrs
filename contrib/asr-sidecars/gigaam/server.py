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
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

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
    ) -> None:
        import torch  # noqa: PLC0415 - deferred so tests can import the module

        import gigaam  # noqa: PLC0415

        self.model_name = model_name
        self.device = device
        self.head = head
        self.vad = vad
        self.batch_size = batch_size

        device_obj = torch.device(device or "cpu")
        self.asr = gigaam.load_model(
            model_name,
            device=device_obj,
            download_root=download_root,
        )
        self.heads = sorted(getattr(self.asr, "heads", {}).keys()) or None
        if self.heads and head not in self.heads:
            raise ValueError(
                f"model {model_name} has heads {self.heads}, not '{head}'"
            )

    @property
    def language_aware(self) -> bool:
        # Only the dual-head models' `transcribe` takes a `language` argument;
        # `transcribe_longform` accepts one for every model.
        return self.heads is not None

    def transcribe(
        self, audio_path: Path, language: Optional[str], word_timestamps: bool = False
    ) -> Any:
        """Return a `TranscriptionResult` or `LongformTranscriptionResult`."""
        lang = (language or "").strip() or None
        try:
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
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.sidecar = sidecar
        yield

    app = FastAPI(title="whisrs GigaAM ASR sidecar", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": sidecar.model_name,
            "head": sidecar.head,
            "device": sidecar.device,
            "vad": sidecar.vad,
        }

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
    )
    logger.info(
        "serving %s (head=%s, device=%s, vad=%s) on %s:%d",
        sidecar.model_name,
        sidecar.head,
        sidecar.device,
        sidecar.vad,
        args.host,
        args.port,
    )
    uvicorn.run(create_app(sidecar), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
