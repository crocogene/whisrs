//! In-process GigaAM v4_rnnt: the exported graphs run through RTen, a
//! pure-Rust ONNX engine — no Python, no onnxruntime, CPU first.
//!
//! Unlike the in-process whisper backend this does not link a C library
//! (GigaAM has none): `contrib/gigaam/export.py` writes the streaming
//! graphs plus `model.json` once, and `[local-gigaam] model_path` points
//! at that directory. Streaming dictation types one utterance per pause —
//! the GigaAM VAD ends each one — and recordings come back with
//! per-segment timings from the same VAD's long-form segmentation.
//!
//! The RNNT decoder takes no prompt: `sends_prompt` is false and
//! `[general] prompt`/vocabulary are dropped on the way to the model (the
//! config gate warns about that).

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use rten::Model;
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::audio::AudioChunk;

use super::decode_wav_samples;
use super::{StreamText, Transcript, TranscriptionBackend, TranscriptionConfig};
use engine::{Event, Models, Stream};

pub mod bundle;
pub mod engine;
pub mod mel;

/// Audio fed to the engine per call: long enough that the ~320 ms encoder
/// packets amortize, short enough to bound each blocking run.
const FEED_CHUNK_SAMPLES: usize = 16_000;

pub struct GigaamBackend {
    /// `[local-gigaam] model_path`, kept for the recording cache identity.
    model_path: String,
    head: Option<String>,
    /// Loaded on first use, not at startup: the graphs weigh ~1 GB. The
    /// load error is stored too, so a broken bundle fails every request
    /// with the same message instead of re-attempting per call.
    models: std::sync::OnceLock<Result<Arc<Models>, Arc<anyhow::Error>>>,
}

impl GigaamBackend {
    pub fn new(model_path: &str, head: Option<&str>) -> Self {
        Self {
            model_path: model_path.to_string(),
            head: head.map(str::to_string),
            models: std::sync::OnceLock::new(),
        }
    }

    fn models(&self) -> anyhow::Result<&Arc<Models>> {
        self.models
            .get_or_init(|| {
                Models::load(Path::new(&self.model_path), self.head.as_deref())
                    .map(Arc::new)
                    .map_err(Arc::new)
            })
            .map_err(|e| {
                anyhow::anyhow!(
                    "GigaAM model bundle at {} unavailable: {e}. Export one with \
                     contrib/gigaam/export.py.",
                    self.model_path
                )
            })
    }
}

/// Feed `samples` to `stream` in `FEED_CHUNK_SAMPLES` chunks (one encoder
/// packet runs per call, so batch it) and flush the tail.
fn feed_i16(stream: &mut Stream, samples: &[i16]) {
    for chunk in samples.chunks(FEED_CHUNK_SAMPLES) {
        stream.feed(chunk);
    }
}

// ---------------------------------------------------------------------------
// VAD: full-clip probabilities (10 s windows + tail) and utterance edges
// ---------------------------------------------------------------------------

fn vad_speech_probs(models: &Models, wave: &[f32]) -> Vec<f32> {
    let vad_mel = &models.vad_mel;
    let frames = vad_mel.frames_for(wave.len());
    if frames == 0 {
        return Vec::new();
    }

    let feature_frames = |start: usize, count: usize| -> Vec<f32> {
        let sample_start = start * vad_mel.hop_length;
        let sample_count = (count - 1) * vad_mel.hop_length + vad_mel.n_fft;
        vad_mel.compute(&wave[sample_start..sample_start + sample_count])
    };

    let window_steps = (models.json.vad.window_sec * 16_000.0
        / (models.json.vad.subsampling_factor as usize * vad_mel.hop_length) as f64)
        .round() as usize;
    let window = window_steps * models.json.vad.subsampling_factor as usize;
    let (complete, tail_frames) = (frames / window, frames % window);

    let mut probs = Vec::with_capacity(frames / models.json.vad.subsampling_factor as usize + 1);
    for begin in (0..complete).step_by(32) {
        let start = begin * window;
        let count = usize::min(32, complete - begin) * window;
        let features = feature_frames(start, count);
        // (mels, B*window) -> (B, mels, window)
        let mels = features.len() / count;
        let mut batch = Vec::with_capacity(features.len());
        for _b in 0..mels {
            for w in 0..count / window {
                let base = w * window;
                for band in 0..mels {
                    let from = band * count + base;
                    batch.extend_from_slice(&features[from..from + window]);
                }
            }
        }
        let lengths = vec![window as i32; count / window];
        probs.extend(vad_forward(
            &models.vad,
            &batch,
            mels,
            count / window,
            &lengths,
        ));
    }
    if tail_frames > 0 {
        let tail = feature_frames(complete * window, tail_frames);
        let lengths = vec![tail_frames as i32];
        probs.extend(vad_forward(
            &models.vad,
            &tail,
            vad_mel.n_mels,
            tail_frames,
            &lengths,
        ));
    }
    probs
}

fn vad_forward(
    vad: &Model,
    features: &[f32],
    mels: usize,
    frames: usize,
    lengths: &[i32],
) -> Vec<f32> {
    use rten::{ValueOrView, ValueView};
    let mut inputs: Vec<(rten::NodeId, ValueOrView)> = Vec::with_capacity(2);
    if let Ok(id) = vad.node_id("features") {
        if let Ok(view) = ValueView::from_shape(&[1, mels, frames], features) {
            inputs.push((id, view.into()));
        }
    }
    if let Ok(id) = vad.node_id("lengths") {
        if let Ok(view) = ValueView::from_shape(&[lengths.len()], lengths) {
            inputs.push((id, view.into()));
        }
    }
    let ids = vad.output_ids().to_vec();
    match vad.run(inputs, &ids, None) {
        Ok(outputs) => match outputs
            .into_iter()
            .next()
            .map(|v| v.into_shape_vec::<f32, 2>())
        {
            Some(Ok((_, data))) => data.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect(),
            _ => {
                warn!("GigaAM VAD produced no probabilities");
                Vec::new()
            }
        },
        Err(e) => {
            warn!("GigaAM VAD run failed: {e}");
            Vec::new()
        }
    }
}

/// Speech regions in seconds: hysteresis over the VAD probabilities
/// (port of `gigaam.vad_utils.speech_timestamps`).
fn speech_timestamps(probs: &[f32], step_sec: f64, duration: f64) -> Vec<(f64, f64)> {
    const THRESHOLD: f32 = 0.5;
    const NEG_THRESHOLD: f32 = 0.35;
    const MIN_SPEECH_DURATION: f64 = 0.1;
    const MIN_SILENCE_DURATION: f64 = 0.1;

    let min_silence_steps = (MIN_SILENCE_DURATION / step_sec - 1e-9).ceil();
    let steps_per_sec = 1.0 / step_sec;
    let mut speeches = Vec::new();
    let mut triggered = false;
    let mut start = 0usize;
    let mut temp_end: Option<usize> = None;
    for (step, &prob) in probs.iter().enumerate() {
        if prob >= THRESHOLD {
            temp_end = None;
            if !triggered {
                triggered = true;
                start = step;
            }
            continue;
        }
        if prob < NEG_THRESHOLD && triggered {
            let end = match temp_end {
                Some(end) => end,
                None => step,
            };
            if step - end + 1 < min_silence_steps as usize {
                continue;
            }
            if (end - start) as f64 * step_sec > MIN_SPEECH_DURATION {
                speeches.push((start as f64 / steps_per_sec, end as f64 / steps_per_sec));
            }
            temp_end = None;
            triggered = false;
        }
    }
    if triggered && duration - start as f64 / steps_per_sec > MIN_SPEECH_DURATION {
        speeches.push((start as f64 / steps_per_sec, duration));
    }
    speeches
}

/// Merge speech regions closer than `merge_gap` and pad, to recording
/// segment boundaries (`segment_audio_file`'s grouping, without its
/// minimum-probability cuts: the streaming decode handles long segments).
fn segment_boundaries(
    speeches: &[(f64, f64)],
    total: f64,
    merge_gap: f64,
    pad: f64,
) -> Vec<(f64, f64)> {
    if speeches.is_empty() {
        return Vec::new();
    }
    let mut boundaries = Vec::new();
    let mut group_start = speeches[0].0;
    let mut group_end = speeches[0].1;
    for region in &speeches[1..] {
        if region.0 - group_end <= merge_gap {
            group_end = group_end.max(region.1);
        } else {
            boundaries.push((group_start, group_end));
            group_start = region.0;
            group_end = region.1;
        }
    }
    boundaries.push((group_start, group_end));
    boundaries
        .into_iter()
        .map(|(start, end)| ((start - pad).max(0.0), (end + pad).min(total)))
        .collect()
}

fn segment_samples(boundaries: &[(f64, f64)], sr: usize) -> Vec<(usize, usize)> {
    boundaries
        .iter()
        .map(|(start, end)| {
            (
                (start * sr as f64).round() as usize,
                (end * sr as f64).round() as usize,
            )
        })
        .collect()
}

#[async_trait]
impl TranscriptionBackend for GigaamBackend {
    async fn transcribe(
        &self,
        audio: &[u8],
        _config: &TranscriptionConfig,
    ) -> anyhow::Result<String> {
        let samples = decode_wav_samples(audio)?;
        let models = Arc::clone(self.models()?);
        let text = tokio::task::spawn_blocking(move || {
            let mut stream = Stream::new(&models);
            feed_i16(&mut stream, &samples);
            stream.flush();
            stream.text()
        })
        .await
        .map_err(|e| anyhow::anyhow!("GigaAM task failed: {e}"))?;
        Ok(text)
    }

    async fn transcribe_segments(
        &self,
        audio: &[u8],
        _config: &TranscriptionConfig,
    ) -> anyhow::Result<Transcript> {
        let samples = decode_wav_samples(audio)?;
        let models = Arc::clone(self.models()?);
        tokio::task::spawn_blocking(move || {
            let wave: Vec<f32> = samples.iter().map(|&s| s as f32 / 32_768.0).collect();
            let probs = vad_speech_probs(&models, &wave);
            let total = wave.len() as f64 / 16_000.0;
            let step_sec = models.json.vad.step_sec;
            let speeches = speech_timestamps(&probs, step_sec, total);
            let boundaries = segment_boundaries(&speeches, total, 0.7, 0.2);
            let mut segments = Vec::new();
            for (from, to) in segment_samples(&boundaries, 16_000) {
                let mut stream = Stream::new(&models);
                stream.feed_f32(&wave[from..to.min(wave.len())]);
                stream.flush();
                let text = stream.text().trim().to_string();
                if text.is_empty() {
                    continue;
                }
                segments.push(super::Segment {
                    start_ms: (from as u64) * 1000 / 16_000,
                    end_ms: (to as u64) * 1000 / 16_000,
                    text,
                    speaker: None,
                    words: None,
                });
            }
            Ok(Transcript { segments })
        })
        .await
        .map_err(|e| anyhow::anyhow!("GigaAM task failed: {e}"))?
    }

    async fn transcribe_stream(
        &self,
        mut audio_rx: mpsc::Receiver<AudioChunk>,
        text_tx: mpsc::Sender<String>,
        _config: &TranscriptionConfig,
    ) -> anyhow::Result<()> {
        let models = Arc::clone(self.models()?);
        info!("using in-process GigaAM ({} head)", models.head_name);
        let result = tokio::task::spawn_blocking(move || {
            let mut stream = Stream::new(&models);
            while let Some(chunk) = audio_rx.blocking_recv() {
                for event in stream.feed(&chunk) {
                    if let Event::Final(text) = event {
                        if !text.is_empty() {
                            text_tx.blocking_send(text).ok();
                        }
                    }
                }
            }
            if let Some(Event::Final(text)) = stream.flush() {
                if !text.is_empty() {
                    text_tx.blocking_send(text).ok();
                }
            }
        })
        .await;
        match result {
            Ok(()) => {
                info!("GigaAM stream finished");
                Ok(())
            }
            Err(e) => anyhow::bail!("GigaAM stream task failed: {e}"),
        }
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    fn sends_prompt(&self, _config: &TranscriptionConfig) -> bool {
        false
    }

    fn stream_text(&self) -> StreamText {
        StreamText::Phrases
    }

    fn max_segment_chunk_secs(&self, _config: &TranscriptionConfig) -> Option<u32> {
        Some(super::UPLOAD_CHUNK_SECS)
    }
}

fn transcribe_wave_placeholder() {}

#[cfg(test)]
mod tests {
    use super::*;

    struct Golden {
        audio: Vec<f32>,
        mel: Vec<f32>,
        mel_frames: usize,
        vad: Vec<f32>,
        text: String,
    }

    fn read_f32(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("fixture readable");
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn goldens() -> Golden {
        let dir = "tests/fixtures/gigaam";
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{dir}/mel.meta")).unwrap())
                .unwrap();
        let text = std::fs::read_to_string(format!("{dir}/stream_text.txt")).unwrap();
        Golden {
            audio: read_f32(&format!("{dir}/audio.f32")),
            mel: read_f32(&format!("{dir}/mel.f32")),
            mel_frames: meta["frames"].as_u64().unwrap() as usize,
            vad: read_f32(&format!("{dir}/vad.f32")),
            text: text.trim().to_string(),
        }
    }

    fn test_mel() -> mel::MelFrontend {
        mel::MelFrontend::new(&bundle::MelConfig {
            sample_rate: 16_000,
            n_mels: 64,
            n_fft: 320,
            win_length: 320,
            hop_length: 160,
            center: false,
            mel_scale: "htk".to_string(),
            norm: None,
            f_min: 0.0,
            f_max: Some(8_000.0),
        })
    }

    /// The Rust log-mel against the numpy reference's output for the same
    /// audio: float32 FFT scatter only.
    #[test]
    fn mel_matches_the_golden() {
        let golden = goldens();
        let mel = test_mel();
        let out = mel.compute(&golden.audio);
        assert_eq!(mel.frames_for(golden.audio.len()), golden.mel_frames);
        assert_eq!(out.len(), golden.mel.len());
        let diff = out
            .iter()
            .zip(&golden.mel)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-3, "mel golden mismatch: max|d| = {diff}");
    }

    fn test_bundle() -> Option<Models> {
        let dir = std::env::var("GIGAAM_TEST_BUNDLE").ok()?;
        Some(Models::load(Path::new(&dir), None).expect("test bundle loads"))
    }

    /// Full streaming chain against the exported graphs. Runs only when
    /// GIGAAM_TEST_BUNDLE points at an export, so plain `cargo test` needs
    /// no 1 GB download.
    #[test]
    fn streaming_matches_the_golden() {
        let Some(models) = test_bundle() else {
            eprintln!("skipping: set GIGAAM_TEST_BUNDLE to an export directory");
            return;
        };
        let models = Arc::new(models);
        let golden = goldens();
        let mut stream = Stream::new(&models);
        for chunk in golden.audio.chunks(16_000) {
            stream.feed_f32(chunk);
        }
        stream.flush();
        assert_eq!(stream.text().trim(), golden.text, "streaming text mismatch");
    }

    /// The VAD probabilities against the numpy reference's output.
    #[test]
    fn vad_matches_the_golden() {
        let Some(models) = test_bundle() else {
            eprintln!("skipping: set GIGAAM_TEST_BUNDLE to an export directory");
            return;
        };
        let models = Arc::new(models);
        let golden = goldens();
        let probs = vad_speech_probs(&models, &golden.audio);
        assert_eq!(probs.len(), golden.vad.len(), "vad step count mismatch");
        let diff = probs
            .iter()
            .zip(&golden.vad)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-3, "vad golden mismatch: max|d| = {diff}");
    }
}
