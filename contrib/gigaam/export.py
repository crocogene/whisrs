#!/usr/bin/env python3
"""Export GigaAM v4_rnnt to the bundle whisrs' `local-gigaam` backend loads.

The backend runs the model in-process through RTen (pure-Rust ONNX engine),
so this script prepares everything it needs into one directory:

- the streaming graphs: conv frontend, step encoder with cache in/outputs,
  the RNNT predictor (`decoder`) and `joint` per head, and the VAD model
- `model.json`: every parameter the Rust side needs — mel configuration,
  streaming context, per-head vocabularies and decoding limits — so no
  gigaam YAML or hydra ever has to be parsed in Rust

One-time step; needs torch and the gigaam package (the same environment the
old sidecar used). RTen itself is only needed by whisrs.

    python export.py --out ~/.local/share/whisrs/gigaam-rten
    python export.py --from-existing /path/to/gigaam-onnx-export  # skip export
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

FORMAT = "whisrs-gigaam-rten/1"
DEFAULT_OUT = os.path.expanduser("~/.local/share/whisrs/gigaam-rten")


def _mel_params(cfg_pre: dict) -> dict:
    """The preprocessor parameters torchaudio's MelSpectrogram receives, with
    the FeatureExtractor defaults filled in (`whisrs` recomputes the same
    filterbank in Rust and must match it exactly)."""
    sample_rate = int(cfg_pre["sample_rate"])
    return {
        "sample_rate": sample_rate,
        "n_mels": int(cfg_pre["features"]),
        "n_fft": int(cfg_pre.get("n_fft", sample_rate // 40)),
        "win_length": int(cfg_pre.get("win_length", sample_rate // 40)),
        "hop_length": int(cfg_pre.get("hop_length", sample_rate // 100)),
        "center": bool(cfg_pre.get("center", True)),
        "mel_scale": cfg_pre.get("mel_scale", "htk"),
        "norm": cfg_pre.get("mel_norm", None),
        "f_min": float(cfg_pre.get("lowfreq", 0.0)),
        "f_max": cfg_pre.get("highfreq", None),
    }


def _vocab(sp_model_path: Path) -> tuple[list[str], int]:
    """Every piece by id, and the blank id (one past the last piece)."""
    from sentencepiece import SentencePieceProcessor

    sp = SentencePieceProcessor()
    sp.load(str(sp_model_path))
    return [sp.id_to_piece(i) for i in range(len(sp))], len(sp)


def _build_model_json(export_dir: Path, prefix: str) -> dict:
    import omegaconf

    manifest = json.loads((export_dir / f"{prefix}.streaming.json").read_text())
    cfg = omegaconf.OmegaConf.load(export_dir / f"{prefix}.yaml")

    contexts = {int(c["future_context_ms"]): int(c["left_context"]) for c in cfg.streaming.contexts}
    future_context_ms = int(manifest["future_context_ms"])
    if future_context_ms not in contexts:
        raise ValueError(f"exported context {future_context_ms} not in {sorted(contexts)}")

    heads = {}
    for name, decoding in cfg.decodings.items():
        path = decoding.get("model_path")
        if not path:
            raise ValueError(f"head {name} has no tokenizer model_path")
        pieces, blank_id = _vocab(export_dir / Path(path).name)
        head_cfg = cfg.heads[name].decoder
        heads[name] = {
            "pieces": pieces,
            "blank_id": blank_id,
            "max_symbols": int(decoding.get("max_symbols_per_step", 10)),
            "pred_hidden": int(head_cfg.pred_hidden),
            "pred_rnn_layers": int(head_cfg.pred_rnn_layers),
        }

    vad_cfg = omegaconf.OmegaConf.load(export_dir / "vad.yaml")
    vad_pre = _mel_params(dict(vad_cfg.preprocessor))
    vad_sub = int(vad_cfg.encoder.subsampling_factor)
    vad_window_sec = float(vad_cfg.vad.window_sec)

    return {
        "format": FORMAT,
        "model_name": prefix,
        "base_model": manifest["model_name"].split("_dynamic")[0].split(f"_{future_context_ms}ms")[0],
        "future_context_ms": future_context_ms,
        "chunk_frames": int(future_context_ms // manifest["frame_shift_ms"]),
        "left_context_frames": contexts[future_context_ms],
        "subsampling_factor": int(manifest["subsampling_factor"]),
        "frame_shift_ms": manifest["frame_shift_ms"],
        "encoder_dim": int(manifest["encoder_dim"]),
        "mel": _mel_params(dict(cfg.preprocessor)),
        "heads": heads,
        "head_order": list(heads.keys()),
        "files": {
            "frontend": manifest["frontend"]["file"],
            "step": manifest["step"]["file"],
            "vad": "vad.onnx",
            "decoder": {name: f"{prefix}_{name}_decoder.onnx" for name in heads},
            "joint": {name: f"{prefix}_{name}_joint.onnx" for name in heads},
        },
        "frontend_states": manifest["frontend"]["states"],
        "step_states": manifest["states"],
        "vad": {
            "mel": vad_pre,
            "subsampling_factor": vad_sub,
            "step_sec": vad_sub * vad_pre["hop_length"] / vad_pre["sample_rate"],
            "window_sec": vad_window_sec,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT, help="bundle directory")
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
    parser.add_argument(
        "--from-existing",
        dest="from_existing",
        default=None,
        help="an existing gigaam to_onnx() output directory: build model.json "
        "beside its graphs instead of exporting",
    )
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.from_existing:
        export_dir = Path(args.from_existing)
        manifests = sorted(export_dir.glob("*.streaming.json"))
        prefix = next(
            (p.name[: -len(".streaming.json")] for p in manifests if p.name != "streaming.json"),
            None,
        )
        if not prefix:
            raise SystemExit(f"no <prefix>.streaming.json in {export_dir}")
        out = export_dir  # model.json belongs beside the graphs it describes
    else:
        import gigaam  # noqa: PLC0415 - needs torch

        print(f"loading {args.model} (streaming, {args.future_context_ms} ms)...", flush=True)
        model = gigaam.load_model(
            args.model,
            streaming=True,
            future_context_ms=args.future_context_ms,
            download_root=args.download_root,
        )
        print(f"exporting graphs to {out} ...", flush=True)
        prefix = model.to_onnx(out, dynamic_context=False)
        print("exported; adding vad.onnx ...", flush=True)
        gigaam.load_model("vad", download_root=args.download_root).to_onnx(out)
        export_dir = out

    model_json = _build_model_json(export_dir, prefix)
    (out / "model.json").write_text(json.dumps(model_json, indent=2) + "\n")

    missing = [
        f
        for key, f in model_json["files"].items()
        for f in ([f] if isinstance(f, str) else f.values())
        if not (export_dir / f).is_file()
    ]
    if missing:
        raise SystemExit(f"bundle incomplete, missing {missing}")
    print(f"bundle ready: {out} (model {model_json['model_name']}, "
          f"{model_json['future_context_ms']} ms context, heads {model_json['head_order']})")


if __name__ == "__main__":
    main()
