# GigaAM for whisrs, in-process

`local-gigaam` runs Sber's [GigaAM](https://github.com/salute-developers/GigaAM) `v4_rnnt`
model **inside the whisrs daemon** through [RTen](https://github.com/robertknight/rten), a
pure-Rust ONNX engine: no onnxruntime, no Python, nothing to keep running — inference is
CPU-first and matches the torch model's output.

This directory holds the one-time exporter. whisrs cannot run a PyTorch model directly, so
you export the graphs once (any machine with Python; the model checkpoints download from
the GigaAM CDN into `~/.cache/gigaam`, ~500 MB), point `[local-gigaam] model_path` at the
result, and from then on whisrs is self-contained.

## Export

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps "gigaam @ git+https://github.com/salute-developers/GigaAM"

python export.py --out ~/.local/share/whisrs/gigaam-rten
```

The bundle holds the streaming graphs (conv frontend, step encoder with cache
in/outputs, the RNNT predictor and joint per head) and the VAD model, plus
`model.json` — the mel parameters, streaming context, per-head vocabularies
and decode limits the daemon reads. ~1.9 GB.

Options: `--model multilingual_v2_rnnt` (21 languages), `--future-context-ms
160|320|640` (streaming lookahead baked into the step graph; default 320),
`--from-existing DIR` to build `model.json` beside a gigaam `to_onnx()` export
you already have.

## Use

```toml
[general]
backend = "local-gigaam"

[local-gigaam]
model_path = "~/.local/share/whisrs/gigaam-rten"
head = "e2e"   # punctuated; "raw" for verbatim
```

Streaming dictation types one utterance per pause (the GigaAM VAD ends each one);
recordings come back with per-segment timings from the same VAD's long-form
segmentation. `[general] prompt` and `vocabulary` do nothing (RNNT takes no prompt).

## Checking a build

`cargo test -p whisrs gigaam` runs the mel/VAD golden tests against fixtures in the
repository. With a bundle present, the full streaming chain is exercised too:

```sh
GIGAAM_TEST_BUNDLE=~/.local/share/whisrs/gigaam-rten cargo test -p whisrs gigaam
```
