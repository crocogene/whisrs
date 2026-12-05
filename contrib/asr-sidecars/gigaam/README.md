# GigaAM ASR sidecar

This helper exposes [GigaAM](https://github.com/salute-developers/GigaAM) —
Sber's open-source acoustic models — as the local HTTP endpoint expected by
whisrs:

```text
POST http://127.0.0.1:8767/transcribe
```

The default model is `v4_rnnt` (Russian and English), served through the
`e2e` head: punctuated and capitalized text suited for dictation. The GigaAM
VAD model segments long audio, so recordings of any length transcribe in
batches with segment and word timings.

The sidecar runs on CPU by default. PyTorch wheels are self-contained, so no
distribution packages are needed beyond Python, `ffmpeg` and a C
toolchain-free pip.

## Requirements

- Python 3.10+ (3.12+ recommended; the rten runtime planned for this sidecar
  needs 3.12+)
- `ffmpeg` on `PATH` (GigaAM decodes all audio through it)
- PyTorch (CPU wheels are fine)

## Install

Create an isolated Python environment:

```bash
cd contrib/asr-sidecars/gigaam
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then install the `gigaam` package itself **without its dependencies** — its
metadata pins `onnxruntime`, which this sidecar never imports (only
`gigaam.onnx_utils` does, and the rten runtime shims the one class it
touches):

```bash
pip install --no-deps "gigaam @ git+https://github.com/salute-developers/GigaAM"
```

On the first start the model checkpoints download from the GigaAM CDN into
`~/.cache/gigaam` — roughly 500 MB for `v4_rnnt`, its two sentencepiece
tokenizers and the VAD model — each verified by checksum.

## RTen runtime (no onnxruntime)

`--runtime rten` runs inference through
[RTen](https://github.com/robertknight/rten), a pure-Rust ONNX engine with
self-contained wheels, for systems that do not package onnxruntime (or want
a ~2 MB runtime instead of one weighing hundreds of MB). Torch stays
installed for the mel preprocessor; every model call — streaming encoder
steps, RNNT decode, VAD — runs in rten.

One-time export (writes ~1.9 GB of graphs):

```bash
python export_onnx.py --out ~/.local/share/whisrs/gigaam-onnx
python server.py --runtime rten --onnx-dir ~/.local/share/whisrs/gigaam-onnx
```

Verified against the torch runtime on the GigaAM example clip: identical
partial texts packet by packet, a bit-exact VAD, and a slightly faster
wall clock. Two limitations for now: exported graphs bake in one
`--future-context-ms` (the export's), and the rten batch path returns
segments without word-level timings (recordings still get per-segment
timings, which is what places their text).

## Run

```bash
python server.py
```

Useful options (env vars in parentheses):

```bash
python server.py \
  --host 127.0.0.1 \        # GIGAAM_HOST
  --port 8767 \             # GIGAAM_PORT
  --model v4_rnnt \         # GIGAAM_MODEL  (or multilingual_v2_rnnt, v2_rnnt, a fine-tuned .ckpt path, ...)
  --head e2e \              # GIGAAM_HEAD   (e2e = punctuated, raw = verbatim; dual-head models only)
  --device cpu \            # GIGAAM_DEVICE (cpu, cuda:0, ...)
  --batch-size 16 \         # GIGAAM_BATCH_SIZE (long-form frame recognizer)
  --future-context-ms 320 \ # GIGAAM_FUTURE_CONTEXT_MS (160/320/640; streaming lookahead)
  --utterance-silence-ms 480 \ # GIGAAM_UTTERANCE_SILENCE_MS (stream endpointing)
  --runtime rten --onnx-dir DIR \ # GIGAAM_RUNTIME / GIGAAM_ONNX_DIR (see below)
  --no-vad                  # GIGAAM_VAD=0  (skip VAD; batch refuses audio over 30 s, no /stream)
```

`GET /health` reports what is loaded.

## Use with whisrs

The `local-gigaam` backend drives both endpoints — streaming dictation and
batch/recordings:

```toml
[general]
backend = "local-gigaam"

[local-gigaam]
url = "http://127.0.0.1:8767"
model = "v4_rnnt"
```

Batch dictation and recordings also work through the generic sidecar backend,
which needs no Rust changes beyond this directory:

```toml
[general]
backend = "asr-sidecar"

[asr-sidecar]
url = "http://127.0.0.1:8767/transcribe"
model = "v4_rnnt"
```

### Streaming

`ws://127.0.0.1:8767/stream` turns one live audio stream into utterance
texts. The client sends binary frames of little-endian i16 PCM, 16 kHz mono
— exactly what whisrs captures — plus JSON text control frames:

- `{"type": "flush"}`: end the utterance now and publish its text
- `{"type": "end"}`: publish and close

The server answers with JSON events:

- `ready` — stream accepted; carries `model`, `future_context_ms`,
  `utterance_silence_ms`
- `speech_start` — the level gate saw speech begin
- `partial` — `text` is the utterance decoded so far (grows word by word;
  the streaming `v4_rnnt` decodes with `--future-context-ms` lookahead)
- `final` — `text` is one complete utterance; sent when the GigaAM VAD sees
  `--utterance-silence-ms` of trailing silence (utterances split there), on
  `flush`, or on `end`. Empties are never sent.
- `error` — `message` explains, the socket closes

A stream feeds the shared model, so requests are serialized server-side;
one dictation stream at a time is the intended use. Try it without whisrs:

```bash
python ws_client.py --file example.wav            # as fast as it decodes
python ws_client.py --file example.wav --realtime # wall-clock pace
```

## Notes

- `hotwords`/`prompt` are accepted per the sidecar contract but ignored:
  GigaAM's RNNT decoder has no hotword biasing.
- `language` is passed to the dual-head models (they accept it; the current
  `v4_rnnt` is ru-en and the setting is a no-op there). Single-head models
  never see it.
- The `e2e` head emits punctuated, capitalized text; `raw` emits the
  verbatim decoding. Pick with `--head`.
- `v4_rnnt` decodes whole audio under 30 s in one pass. Longer audio always
  goes through the VAD long-form path (`--no-vad` disables it and such
  requests are refused).
- CPU speed: the first request is slow while PyTorch warms up; expect
  roughly real-time transcription of dictation-length audio on a modern
  x86-64 machine. `torch.set_num_threads` follows your core count.
- The models are MIT-licensed like the GigaAM repository; check the
  [GigaAM releases](https://github.com/salute-developers/GigaAM) and the
  Hugging Face model cards for anything you serve commercially.
