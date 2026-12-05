#!/usr/bin/env python3
"""Feed a WAV file to the sidecar's /stream WebSocket and print the events.

A debugging and demonstration client for the streaming endpoint the whisrs
`local-gigaam` backend uses. Streams the file as little-endian i16 PCM
frames; pass --realtime to pace the feed at wall-clock rate, otherwise it
runs as fast as the server decodes.

    python ws_client.py --file example.wav
    python ws_client.py --file example.wav --realtime
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import wave

import websockets

SAMPLE_RATE = 16_000


def pcm_frames(path: str, frame_ms: int) -> tuple[bytes, int]:
    with wave.open(path, "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE:
            raise SystemExit(f"{path}: {wav.getframerate()} Hz, need {SAMPLE_RATE}")
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        if width != 2:
            raise SystemExit(f"{path}: {width * 8}-bit samples, need 16-bit")
        raw = wav.readframes(wav.getnframes())
    if channels > 1:
        # Keep channel 0 only.
        frames = memoryview(raw)
        step = 2 * channels
        raw = b"".join(frames[i : i + 2] for i in range(0, len(frames), step))
    frame_bytes = SAMPLE_RATE * 2 * frame_ms // 1000
    return raw, frame_bytes


async def run(url: str, path: str, frame_ms: int, realtime: bool) -> None:
    raw, frame_bytes = pcm_frames(path, frame_ms)
    async with websockets.connect(url, max_size=None) as ws:
        async def reader() -> None:
            async for message in ws:
                event = json.loads(message)
                kind = event.pop("type")
                print(f"{kind:>12}: {event}" if event else f"{kind:>12}")

        read = asyncio.create_task(reader())

        async def sender() -> None:
            for offset in range(0, len(raw), frame_bytes):
                await ws.send(raw[offset : offset + frame_bytes])
                if realtime:
                    await asyncio.sleep(frame_ms / 1000)
            await ws.send(json.dumps({"type": "end"}))

        await asyncio.wait_for(sender(), timeout=None)
        with contextlib.suppress(asyncio.TimeoutError, websockets.ConnectionClosed):
            await asyncio.wait_for(read, timeout=120)
        read.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8767/stream")
    parser.add_argument("--file", required=True, help="16 kHz mono i16 WAV")
    parser.add_argument("--frame-ms", type=int, default=100)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.url, args.file, args.frame_ms, args.realtime))


if __name__ == "__main__":
    main()
