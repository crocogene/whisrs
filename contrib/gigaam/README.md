# GigaAM v4 in whisrs

`local-gigaam` runs Sber's GigaAM v4 RNNT (Russian, streaming) inside the
daemon, through [RTen](https://github.com/robertknight/rten): no onnxruntime,
no Python, no sidecar. The model comes in two pieces that meet at setup:

- the **skeleton**: the exported graphs with their weights externalized,
  shipped in the binary (`src/transcription/gigaam/bundles/v4-rnnt/`)
- the **weights**: the official `model.safetensors` and `vad.safetensors`
  from [huggingface.co/ai-sage/GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4),
  which `whisrs setup` downloads (about 492 MB) under their `.data` names
  (`model.safetensors.data`, `vad.safetensors.data`) beside the graphs

The graphs reference those files by offset (RTen only accepts
`data`-style extensions for external data, so the downloaded bytes gain a
name, never a transformation); where a graph needs a weight transposed
(the export traced `x @ w.T`), it carries a Transpose node over the
external tensor that RTen folds away at load, verified bit-exact against
the graphs with embedded weights.

## Using it

```
whisrs setup          # pick local-gigaam, enter on the model step
```

or in config.toml:

```toml
[general]
backend = "local-gigaam"

[local-gigaam]
model_path = "~/.local/share/whisrs/models/gigaam-v4-rnnt"
head = "e2e"   # e2e: punctuated and capitalized; raw: verbatim
```

The `head` key picks which of the two transcript heads to serve (`e2e` or
`raw`) on dual-head exports; single-head exports ignore it.

## Re-exporting the skeleton

For maintainers, when the upstream model changes or the context size does.
One-time, needs Python with torch, the gigaam package, onnx, and
transformers <5; the venv the first export used also had rten (Python
bindings) for verification.

```
python contrib/gigaam/export.py --from-hf ai-sage/GigaAM-v4 --out /tmp/export
```

- downloads the repo files (or takes a local checkout:
  `--from-hf /path/to/checkout`)
- traces the streaming graphs at `--future-context-ms` (default 320,
  choices 160/320/640) plus `vad.onnx` from the official safetensors
- externalizes every weight that matches them, directly or as a
  transpose, into references to the safetensors themselves, and stores
  what is left (code-derived
  constants, the decoders' fused LSTM weights) in the graphs as fp16 where
  that is lossless (RTen widens fp16 back to fp32 at load, so the numbers
  are unchanged)

Then refresh `src/transcription/gigaam/bundles/v4-rnnt/` with `model.json`
and the seven graphs the new export wrote (not the safetensors, not the
intermediates), and verify before committing:

```
GIGAAM_TEST_BUNDLE=<dir with the graphs and the two *.data files> cargo test gigaam
```

The golden fixtures in `tests/fixtures/gigaam/` hold the mel, VAD and
streaming texts of a fixed clip; the exported graphs must reproduce them.
