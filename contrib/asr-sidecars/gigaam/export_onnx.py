#!/usr/bin/env python3
"""One-time export of GigaAM graphs to ONNX for `--runtime rten`.

Writes the streaming frontend/step graphs, the whole-audio batch graph, the
RNNT heads with their sentencepiece tokenizers and the VAD model into an
output directory, together with the manifest and config the runtime loads.

    python export_onnx.py --out ~/.local/share/whisrs/gigaam-onnx

Needs torch and the gigaam package (the same venv as `--runtime torch`).
"""

from __future__ import annotations

import argparse
import os
import time

DEFAULT_OUT = os.path.expanduser("~/.local/share/whisrs/gigaam-onnx")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory")
    parser.add_argument(
        "--model",
        default=os.getenv("GIGAAM_MODEL", "v4_rnnt"),
        help="streaming model to export (v4_rnnt, multilingual_v2_rnnt, ...)",
    )
    parser.add_argument(
        "--future-context-ms",
        type=int,
        choices=[160, 320, 640],
        default=int(os.getenv("GIGAAM_FUTURE_CONTEXT_MS", "320")),
        help="streaming lookahead baked into the step graph (default 320)",
    )
    parser.add_argument(
        "--download-root",
        default=os.getenv("GIGAAM_DOWNLOAD_ROOT"),
        help="where gigaam stores checkpoints (default ~/.cache/gigaam)",
    )
    args = parser.parse_args()

    import gigaam  # noqa: PLC0415 - needs torch; not imported by server.py

    start = time.time()
    print(f"loading {args.model} (streaming, {args.future_context_ms} ms)...", flush=True)
    model = gigaam.load_model(
        args.model,
        streaming=True,
        future_context_ms=args.future_context_ms,
        download_root=args.download_root,
    )
    print(f"loaded in {time.time() - start:.1f}s; exporting to {args.out}", flush=True)
    prefix = model.to_onnx(args.out, dynamic_context=False)
    print(f"exported streaming graphs: {prefix}", flush=True)

    start = time.time()
    gigaam.load_model("vad", download_root=args.download_root).to_onnx(args.out)
    print(f"exported vad in {time.time() - start:.1f}s", flush=True)
    print(f"done: {args.out} — run the sidecar with "
          f"--runtime rten --onnx-dir {args.out}", flush=True)


if __name__ == "__main__":
    main()
