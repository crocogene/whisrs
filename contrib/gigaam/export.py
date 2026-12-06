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
import sys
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


def _safetensors_index(st_dir: Path) -> dict[str, list[tuple]]:
    """Every tensor of both safetensors files, by name: (file, dtype, shape,
    offset, length) — the offset absolute in the file, ready both for
    reading and for an ONNX external_data reference (safetensors stores
    offsets relative to its data section, after the 8-byte length and the
    JSON header). One tensor may exist in both files; the value check picks
    the right one."""
    import struct

    index: dict[str, list[tuple]] = {}
    for fname in ("model.safetensors", "vad.safetensors"):
        path = st_dir / fname
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
            data_start = 8 + n
        for name, t in header.items():
            if name == "__metadata__":
                continue
            index.setdefault(name, []).append(
                (
                    fname,
                    t["dtype"],
                    t["shape"],
                    data_start + t["data_offsets"][0],
                    t["data_offsets"][1] - t["data_offsets"][0],
                )
            )
    return index


def _as_f32(raw: bytes, data_type: int) -> bytes | None:
    """`raw` widened to little-endian fp32 bytes, for bitwise comparison;
    None for a type (or shape) this script does not reason about."""
    import numpy as np
    import onnx

    try:
        if data_type == onnx.TensorProto.FLOAT:
            return np.asarray(raw, dtype=np.uint8).tobytes()
        if data_type == onnx.TensorProto.FLOAT16:
            return np.frombuffer(raw, dtype="<f2").astype("<f4").tobytes()
    except Exception:
        return None
    return None


def _matches(init, entry, st_dir: Path) -> bool:
    """Whether initializer `init` holds the same values as safetensors
    tensor `entry` (a fp32 initializer may hold widened fp16 weights, and a
    graph may keep them fp16 too)."""
    import numpy as np
    import onnx

    if list(init.dims) != entry[2] or not init.raw_data:
        return False
    with (st_dir / entry[0]).open("rb") as f:
        f.seek(entry[3])
        st_bytes = f.read(entry[4])
    st_f32 = {
        "F32": lambda b: b,
        "F16": lambda b: np.frombuffer(b, dtype="<f2").astype("<f4").tobytes(),
    }
    widen = st_f32.get(entry[1])
    if widen is None or init.data_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
        return False
    return _as_f32(init.raw_data, init.data_type) == widen(st_bytes)


def _matches_transposed(init, entry, st_dir: Path) -> bool:
    """Whether a 2-D initializer holds the transpose of the safetensors
    tensor: the vendored export feeds `x @ w.t()` to the tracer, which bakes
    `w.t()` under a synthetic name. The graph gets a Transpose node over the
    external tensor instead, which RTen folds away at load."""
    import numpy as np
    import onnx

    (rows, cols) = entry[2]
    if list(init.dims) != [cols, rows] or not init.raw_data:
        return False
    if init.data_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
        return False
    with (st_dir / entry[0]).open("rb") as f:
        f.seek(entry[3])
        dtype = "<f4" if entry[1] == "F32" else "<f2"
        st = np.frombuffer(f.read(entry[4]), dtype).reshape(rows, cols)
    dtype = "<f4" if init.data_type == onnx.TensorProto.FLOAT else "<f2"
    mine = np.frombuffer(init.raw_data, dtype).reshape(cols, rows)
    return np.array_equal(mine, st.T)


def _as_f16(init) -> bool:
    """Rewrite an embedded fp32 initializer as fp16; False when any value
    would change (RTen widens fp16 weights back to fp32 at load, so a
    lossless conversion keeps the graph numerically the same)."""
    import numpy as np
    import onnx

    if init.data_type != onnx.TensorProto.FLOAT or not init.raw_data:
        return False
    f32 = np.frombuffer(init.raw_data, dtype="<f4")
    f16 = f32.astype("<f2")
    if not np.array_equal(f32, f16.astype("<f4")):
        return False
    init.raw_data = f16.tobytes()
    init.data_type = onnx.TensorProto.FLOAT16
    return True


def _candidates(index: dict[str, list[tuple]], name: str) -> list[tuple]:
    """The index entries whose key is `name` or ends in `.name`: the graphs
    strip varying module prefixes (`model.encoder.`, `model.heads.e2e.`, ...)
    off the checkpoint names. The value check picks among the rest."""
    exact = index.get(name)
    if exact is not None:
        return exact
    found: list[tuple] = []
    for key, entries in index.items():
        if key.endswith(name) and key[-len(name) - 1] == ".":
            found.extend(entries)
    return found


def _externalize(export_dir: Path, st_dir: Path, files: list[str]) -> dict:
    """Rewrite `files` beside `export_dir` so their weights reference
    `weights.data` — the concatenation of the official safetensors files,
    which setup builds with a plain byte copy — and shrink what is left to
    fp16 (RTen widens fp16 back to fp32 at load, so a lossless conversion
    keeps the graph numerically the same). A weight that is the transpose
    of its source gets a Transpose node over the external tensor, which
    RTen folds away at load. Returns the parts `weights.data` is built
    from."""
    import onnx
    from onnx.external_data_helper import set_external_data

    index = _safetensors_index(st_dir)
    parts = []
    shift = 0
    for fname in ("model.safetensors", "vad.safetensors"):
        size = (st_dir / fname).stat().st_size
        parts.append({"file": fname, "start": shift, "bytes": size})
        shift += size

    (direct, flipped, packed, kept) = (0, 0, 0, 0)
    two_d: dict[tuple, list[tuple]] = {}
    for entries in index.values():
        for entry in entries:
            if len(entry[2]) == 2:
                (rows, cols) = entry[2]
                two_d.setdefault((cols, rows), []).append(entry)

    def corners(t) -> tuple:
        return (t[0, 0], t[0, -1], t[-1, 0], t[-1, -1])

    for fname in files:
        (fd, ff, fp, fk) = (0, 0, 0, 0)
        path = export_dir / fname
        model = onnx.load(path)
        for init in model.graph.initializer:
            matched = None
            transpose = False
            for entry in _candidates(index, init.name):
                if _matches(init, entry, st_dir):
                    (matched, transpose) = (entry, False)
                    break
            if matched is None and len(init.dims) == 2:
                (cols, rows) = init.dims
                import numpy as np

                dtype = "<f4" if init.data_type == onnx.TensorProto.FLOAT else "<f2"
                mine = np.frombuffer(init.raw_data, dtype).reshape(cols, rows)
                for entry in two_d.get((cols, rows), ()):
                    with (st_dir / entry[0]).open("rb") as f:
                        f.seek(entry[3])
                        sdt = "<f4" if entry[1] == "F32" else "<f2"
                        st = np.frombuffer(f.read(entry[4]), sdt).reshape(rows, cols)
                    if corners(mine) != corners(st.T):
                        continue
                    if _matches_transposed(init, entry, st_dir):
                        (matched, transpose) = (entry, True)
                        break
            if matched is not None:
                name = init.name
                dims = list(init.dims)
                if transpose:
                    # The external tensor holds the source layout; the
                    # Transpose node restores the shape the consumer wants.
                    holder = f"ext/{name}"
                    (dims, dtype) = (matched[2], matched[1])
                    tr = onnx.helper.make_node(
                        "Transpose",
                        inputs=[holder],
                        outputs=[name],
                        perm=[1, 0],
                        name=f"ext/{name}",
                    )
                    model.graph.node.insert(0, tr)
                else:
                    (holder, dims, dtype) = (name, matched[2], matched[1])
                init.name = holder
                init.ClearField("dims")
                init.dims.extend(dims)
                init.data_type = {
                    "F32": onnx.TensorProto.FLOAT,
                    "F16": onnx.TensorProto.FLOAT16,
                }[dtype]
                set_external_data(
                    init,
                    location="weights.data",
                    offset=parts[0 if matched[0] == "model.safetensors" else 1]["start"]
                    + matched[3],
                    length=matched[4],
                )
                init.data_location = onnx.TensorProto.EXTERNAL
                init.ClearField("raw_data")
                if transpose:
                    (ff, flipped) = (ff + 1, flipped + 1)
                else:
                    (fd, direct) = (fd + 1, direct + 1)
            elif _as_f16(init):
                (fp, packed) = (fp + 1, packed + 1)
            else:
                (fk, kept) = (fk + 1, kept + 1)
        with path.open("wb") as f:
            f.write(model.SerializeToString())
        print(
            f"{fname}: {fd} weights -> weights.data, {ff} transposed -> "
            f"weights.data, {fp} stored as fp16, {fk} unchanged"
        )
    return {"parts": parts}


def _export_from_hf(source: str, out: Path, future_context_ms: int) -> tuple[Path, Path]:
    """Export the streaming graphs and vad.onnx from an ai-sage/GigaAM-v4
    checkout — a local directory with modeling_gigaam.py, config.json and
    the safetensors, or a hub repo id — through the modeling_gigaam.py
    wrapper that ships with it (needs transformers <5). Returns (export
    directory, source directory); the prefix comes from the manifest."""
    import torch  # noqa: PLC0415 - needs torch
    from transformers import AutoModel  # noqa: PLC0415 - transformers <5

    if os.path.isdir(str(source)):
        src = Path(source)
    else:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        src = Path(snapshot_download(str(source)))
    hf = AutoModel.from_pretrained(str(src), trust_remote_code=True)
    mod = sys.modules[type(hf).__module__]
    export_dir = out
    export_dir.mkdir(parents=True, exist_ok=True)
    mod.export_onnx(
        hf.model,
        str(export_dir),
        future_context_ms=future_context_ms,
        streaming=True,
        dynamic_context=False,
    )
    manifests = sorted(export_dir.glob("*.streaming.json"))
    prefix = next(
        (p.name[: -len(".streaming.json")] for p in manifests if p.name != "streaming.json"),
        None,
    )
    if not prefix:
        raise SystemExit(f"no <prefix>.streaming.json written to {export_dir}")

    # The VAD: built from vad_config.json + vad.safetensors exactly as the
    # wrapper's longform path loads it, and exported like gigaam's
    # GigaAMVAD.to_onnx (features, lengths -> logits).
    cfg = json.loads((src / "vad_config.json").read_text())
    vad = mod._GigaAMVAD(cfg)  # noqa: SLF001 - the wrapper's own loader
    from safetensors.torch import load_file  # noqa: PLC0415

    vad.load_state_dict(load_file(str(src / "vad.safetensors")), strict=True)
    vad.eval()
    feats = cfg["encoder"]["feat_in"]
    mod.onnx_converter(
        "vad",
        vad,
        str(export_dir),
        inputs=(torch.randn(2, feats, 200), torch.tensor([200, 100])),
        input_names=["features", "lengths"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch", 2: "frames"},
            "lengths": {0: "batch"},
            "logits": {0: "batch", 1: "steps"},
        },
    )
    from omegaconf import OmegaConf  # noqa: PLC0415

    OmegaConf.save(OmegaConf.create(cfg), export_dir / "vad.yaml")
    return export_dir, src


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
    parser.add_argument(
        "--from-hf",
        dest="from_hf",
        default=None,
        help="a local ai-sage/GigaAM-v4 checkout (modeling_gigaam.py, "
        "config.json, *.safetensors, *.model) or a hub repo id: export the "
        "streaming graphs from the official safetensors through the repo's "
        "own modeling_gigaam.py wrapper (needs transformers <5)",
    )
    parser.add_argument(
        "--safetensors",
        dest="safetensors",
        default=None,
        help="a directory with model.safetensors and vad.safetensors from "
        "huggingface.co/ai-sage/GigaAM-v4: graph initializers that match one "
        "of its tensors are rewritten to reference it in place, so setup "
        "downloads the official weights instead of a bulky copy. Unmatched "
        "weights stay in the graphs, as fp16 when that is lossless.",
    )
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.from_hf:
        export_dir, hf_src = _export_from_hf(args.from_hf, out, args.future_context_ms)
    elif args.from_existing:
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

    if args.from_hf:
        prefix = next(
            (
                p.name[: -len(".streaming.json")]
                for p in sorted(export_dir.glob("*.streaming.json"))
                if p.name != "streaming.json"
            ),
            None,
        )
        if not prefix:
            raise SystemExit(f"no <prefix>.streaming.json in {export_dir}")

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
    if args.safetensors or args.from_hf:
        files = [
            f
            for key, f in model_json["files"].items()
            for f in ([f] if isinstance(f, str) else f.values())
        ]
        _externalize(export_dir, Path(args.safetensors or hf_src), files)
    print(f"bundle ready: {out} (model {model_json['model_name']}, "
          f"{model_json['future_context_ms']} ms context, heads {model_json['head_order']})")


if __name__ == "__main__":
    main()
