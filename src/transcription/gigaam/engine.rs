//! The GigaAM streaming engine: loaded graphs, per-stream state, RNNT
//! greedy decode, and VAD endpointing.
//!
//! This mirrors a validated numpy+rten reference: the streaming partials it
//! produces are identical, packet by packet, to gigaam's own
//! `GigaAMStreaming` on torch, and the VAD probabilities match within
//! 9e-7. The goldens in `tests/fixtures/gigaam/` pin the behavior for
//! `cargo test`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::bail;
use rten::{Model, Value, ValueOrView, ValueView};

use super::bundle::{ModelJson, TensorSchema};
use tracing::warn;

const SAMPLE_RATE: usize = 16_000;

// Endpointing constants: the speech gate, the VAD scan cadence, and the
// trailing silence that ends one streamed utterance.
const RMS_SPEECH_DBFS: f32 = -40.0;
const PREROLL_MS: usize = 300;
const VAD_WINDOW_MS: usize = 4_000;
const VAD_TICK_MS: usize = 200;
const MIN_SPEECH_MS: usize = 300;
const UTTERANCE_SILENCE_MS: usize = 480;
const SPEECH_THRESHOLD: f32 = 0.5;
const SILENCE_THRESHOLD: f32 = 0.35;

fn load_model(dir: &Path, file: &str) -> anyhow::Result<Model> {
    Model::load_file(dir.join(file))
        .map_err(|e| anyhow::anyhow!("loading {}: {e}", dir.join(file).display()))
}

/// All output ids, in the graph's declared order — the order every consumer
/// here indexes them by.
fn output_ids(model: &Model) -> Vec<rten::NodeId> {
    model.output_ids().to_vec()
}

/// Flatten an output into (shape, flat data), whatever rank it has.
fn to_f32_flat(value: Value) -> anyhow::Result<(Vec<usize>, Vec<f32>)> {
    fn try_rank<const N: usize>(v: &mut Option<Value>) -> Option<(Vec<usize>, Vec<f32>)> {
        let (shape, data) = v.take()?.into_shape_vec::<f32, N>().ok()?;
        Some((shape.to_vec(), data))
    }
    let mut v = Some(value);
    for _ in 0..4 {
        if let Some(x) = try_rank::<1>(&mut v) {
            return Ok(x);
        }
        if let Some(x) = try_rank::<2>(&mut v) {
            return Ok(x);
        }
        if let Some(x) = try_rank::<3>(&mut v) {
            return Ok(x);
        }
        if let Some(x) = try_rank::<4>(&mut v) {
            return Ok(x);
        }
    }
    bail!("model output is not an f32 tensor of rank 1..=4")
}

/// ONNX `i64` outputs arrive as `i32` (RTen narrows them).
fn to_i32_flat(value: Value) -> anyhow::Result<Vec<i32>> {
    fn try_rank<const N: usize>(v: &mut Option<Value>) -> Option<Vec<i32>> {
        let (_, data) = v.take()?.into_shape_vec::<i32, N>().ok()?;
        Some(data)
    }
    let mut v = Some(value);
    for _ in 0..4 {
        if let Some(x) = try_rank::<1>(&mut v) {
            return Ok(x);
        }
        if let Some(x) = try_rank::<2>(&mut v) {
            return Ok(x);
        }
    }
    bail!("model output is not an i32 tensor of rank 1..=2")
}

fn zeros(schema: &[TensorSchema]) -> Vec<Vec<f32>> {
    schema
        .iter()
        .map(|s| {
            let len: usize = s.shape.iter().map(|&d| d.max(0) as usize).product();
            vec![0f32; len]
        })
        .collect()
}

/// An f32 input view for `shape`, or an error naming it.
fn f32_input<'a>(
    model: &Model,
    name: &str,
    shape: &[usize],
    data: &'a [f32],
) -> anyhow::Result<(rten::NodeId, ValueOrView<'a>)> {
    let id = model.node_id(name)?;
    let view =
        ValueView::from_shape(shape, data).map_err(|e| anyhow::anyhow!("input {name}: {e}"))?;
    Ok((id, view.into()))
}

/// An i32 input view (ONNX `i64` inputs are passed as `i32`).
fn i32_input<'a>(
    model: &Model,
    name: &str,
    shape: &[usize],
    data: &'a [i32],
) -> anyhow::Result<(rten::NodeId, ValueOrView<'a>)> {
    let id = model.node_id(name)?;
    let view =
        ValueView::from_shape(shape, data).map_err(|e| anyhow::anyhow!("input {name}: {e}"))?;
    Ok((id, view.into()))
}

/// Collect model inputs, warning and aborting on the first bad one (an
/// unusable input makes the whole run pointless anyway).
fn inputs_vec(
    items: Vec<anyhow::Result<(rten::NodeId, ValueOrView)>>,
) -> Option<Vec<(rten::NodeId, ValueOrView)>> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Ok(pair) => out.push(pair),
            Err(e) => {
                warn!("GigaAM input: {e}");
                return None;
            }
        }
    }
    Some(out)
}

fn schema_shape(schema: &[TensorSchema], i: usize) -> Vec<usize> {
    schema[i].shape.iter().map(|&d| d.max(0) as usize).collect()
}

// ---------------------------------------------------------------------------
// loaded models
// ---------------------------------------------------------------------------

/// The exported bundle, loaded once and shared by every stream.
pub struct Models {
    pub json: ModelJson,
    pub dir: PathBuf,
    pub frontend: Model,
    pub step: Model,
    pub vad: Model,
    pub decoder: Model,
    pub joint: Model,
    /// The head this instance serves (`e2e` unless there is only `raw`).
    pub head_name: String,
    /// Mel front end for the ASR preprocessor.
    pub mel: super::mel::MelFrontend,
    /// Mel front end for the VAD preprocessor (same recipe, own filterbank).
    pub vad_mel: super::mel::MelFrontend,
}

impl Models {
    pub fn load(dir: &Path, head: Option<&str>) -> anyhow::Result<Self> {
        let json = ModelJson::load(dir)?;
        let head_name = match head {
            Some(h) => {
                if !json.head_order.iter().any(|name| name == h) {
                    bail!("head {h:?} not in the exported heads {:?}", json.head_order);
                }
                h.to_string()
            }
            None => json
                .head_order
                .iter()
                .find(|name| name.as_str() == "e2e")
                .cloned()
                .or_else(|| json.head_order.first().cloned())
                .ok_or_else(|| anyhow::anyhow!("the export has no heads"))?,
        };

        Ok(Self {
            frontend: load_model(dir, &json.files.frontend)?,
            step: load_model(dir, &json.files.step)?,
            vad: load_model(dir, &json.files.vad)?,
            decoder: load_model(dir, &json.files.decoder[&head_name])?,
            joint: load_model(dir, &json.files.joint[&head_name])?,
            head_name,
            mel: super::mel::MelFrontend::new(&json.mel),
            vad_mel: super::mel::MelFrontend::new(&json.vad.mel),
            json,
            dir: dir.to_path_buf(),
        })
    }
}

// ---------------------------------------------------------------------------
// one streaming transcription
// ---------------------------------------------------------------------------

/// Text events a stream produces, mirroring the sidecar protocol.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    SpeechStart,
    /// New text of the utterance so far (unstable tail stripped).
    Partial(String),
    /// One complete utterance.
    Final(String),
}

/// One streaming transcription: feed PCM packets, collect events. Create a
/// fresh one per dictation or recording segment.
pub struct Stream {
    models: Arc<Models>,
    blank_id: u32,
    max_symbols: u32,

    wave: Vec<f32>,
    /// Log-mel of audio not yet fed to the encoder, mel-major
    /// (`out[band * frames + frame]`), `pending_frames` frames wide.
    pending: Vec<f32>,
    pending_frames: usize,
    preroll: Vec<f32>,
    recent: Vec<f32>,

    front: Vec<Vec<f32>>,
    caches: Vec<Vec<f32>>,
    position: i32,
    cache_valid: i32,

    tokens: Vec<u32>,
    published: String,
    previous: Option<u32>,
    hidden: Option<(Vec<f32>, Vec<f32>)>,
    prediction: Option<Vec<f32>>,
    prediction_hidden: Option<(Vec<f32>, Vec<f32>)>,
    frame_offset: usize,

    finished: bool,
    speech_seen: bool,
    speech_ms: f32,
    since_vad_ms: f32,
}

impl Stream {
    pub fn new(models: &Arc<Models>) -> Self {
        let head = &models.json.heads[&models.head_name];
        Self {
            models: Arc::clone(models),
            blank_id: head.blank_id,
            max_symbols: head.max_symbols,
            wave: Vec::new(),
            pending: Vec::new(),
            pending_frames: 0,
            preroll: Vec::new(),
            recent: Vec::new(),
            front: zeros(&models.json.frontend_states),
            caches: zeros(&models.json.step_states),
            position: 0,
            cache_valid: 0,
            tokens: Vec::new(),
            published: String::new(),
            previous: None,
            hidden: None,
            prediction: None,
            prediction_hidden: None,
            frame_offset: 0,
            finished: false,
            speech_seen: false,
            speech_ms: 0.0,
            since_vad_ms: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(&self.models);
    }

    /// The settled text so far (`Partial` deltas excluded).
    pub fn text(&self) -> String {
        self.published.clone()
    }

    /// Feed one little-endian i16 PCM packet; returns the events to send.
    pub fn feed(&mut self, pcm: &[i16]) -> Vec<Event> {
        let f32_samples: Vec<f32> = pcm.iter().map(|&s| s as f32 / 32_768.0).collect();
        self.feed_f32(&f32_samples)
    }

    /// Feed already-converted float32 audio (recording segments, tests).
    pub fn feed_f32(&mut self, samples: &[f32]) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        let mut events = Vec::new();
        let rms_dbfs = rms_dbfs(&samples);

        if !self.speech_seen {
            append_window(&mut self.preroll, &samples, PREROLL_MS * SAMPLE_RATE / 1000);
            if rms_dbfs < RMS_SPEECH_DBFS {
                return events;
            }
            self.speech_seen = true;
            self.wave = std::mem::take(&mut self.preroll);
            events.push(Event::SpeechStart);
        }

        self.wave.extend_from_slice(&samples);
        append_window(
            &mut self.recent,
            &samples,
            VAD_WINDOW_MS * SAMPLE_RATE / 1000,
        );
        self.speech_ms += samples.len() as f32 * 1000.0 / SAMPLE_RATE as f32;
        self.since_vad_ms += samples.len() as f32 * 1000.0 / SAMPLE_RATE as f32;

        self.mel_new_audio();
        if let Some(text) = self.publish(false) {
            events.push(Event::Partial(text));
        }
        if self.since_vad_ms >= VAD_TICK_MS as f32 {
            self.since_vad_ms = 0.0;
            if let Some(event) = self.vad_tick() {
                events.push(event);
            }
        }
        events
    }

    /// End the utterance now: run the tail packet and publish everything.
    /// `None` when the stream published nothing.
    pub fn flush(&mut self) -> Option<Event> {
        if self.finished {
            return None;
        }
        let text = self.finalize();
        self.finished = true;
        (!text.is_empty()).then_some(Event::Final(text))
    }

    /// Run the tail packet (padded, masked) and settle the published text.
    fn finalize(&mut self) -> String {
        let size = self.packet_frames();
        let avail = self.pending_frames;
        let frames = avail.div_ceil(size) * size;
        self.run_encoder(frames, avail, true);
        self.publish(true);
        self.published.clone()
    }

    fn packet_frames(&self) -> usize {
        self.models.json.chunk_frames as usize
    }

    fn mel_new_audio(&mut self) {
        let frames = self.models.mel.frames_for(self.wave.len());
        if frames == 0 {
            return;
        }
        let hop = self.models.mel.hop_length;
        let n_fft = self.models.mel.n_fft;
        let count = (frames - 1) * hop + n_fft;
        let feats = self.models.mel.compute(&self.wave[..count]);
        self.wave.drain(..frames * hop);
        self.pending.extend_from_slice(&feats);
        self.pending_frames += frames;
    }

    /// One frontend + step pass over `frames` pending mel frames. On the
    /// final pass `frames` may exceed `true_count`: the tail is zero-padded
    /// and the true count rides in `feature_lengths` for masking, exactly
    /// as gigaam's own torch encoder pads it.
    fn run_encoder(&mut self, frames: usize, true_count: usize, _final_: bool) {
        if frames == 0 {
            return;
        }
        let models = Arc::clone(&self.models);
        let n_mels = models.mel.n_mels;
        let enc_dim = models.json.encoder_dim;

        let mut mel = self.pending[..n_mels * frames].to_vec();
        self.pending.drain(..n_mels * frames);
        self.pending_frames -= frames;
        if frames > true_count {
            // Zero every band's padding tail.
            for band in 0..n_mels {
                for slot in &mut mel[band * frames + true_count..(band + 1) * frames] {
                    *slot = 0.0;
                }
            }
        }

        let frontend = &models.frontend;
        let mut input_specs: Vec<anyhow::Result<(rten::NodeId, ValueOrView)>> =
            Vec::with_capacity(2 + self.front.len());
        input_specs.push(f32_input(frontend, "features", &[1, n_mels, frames], &mel));
        let true_count_i = [true_count as i32];
        input_specs.push(i32_input(frontend, "feature_lengths", &[1], &true_count_i));
        for (i, state) in self.front.iter().enumerate() {
            let shape = schema_shape(&models.json.frontend_states, i);
            input_specs.push(f32_input(frontend, &format!("front_{i}"), &shape, state));
        }
        let Some(inputs) = inputs_vec(input_specs) else {
            return;
        };
        let ids = output_ids(frontend);
        let Ok(outputs) = frontend.run(inputs, &ids, None) else {
            warn!("GigaAM frontend run failed");
            return;
        };
        let mut outputs = outputs.into_iter();
        let (pre_shape, pre_encoded) = match outputs.next().map(to_f32_flat) {
            Some(Ok(x)) => x,
            _ => {
                warn!("GigaAM frontend produced no features");
                return;
            }
        };
        let enc_len = match outputs.next().map(to_i32_flat) {
            Some(Ok(v)) => v[0].max(0) as usize,
            _ => {
                warn!("GigaAM frontend produced no lengths");
                return;
            }
        };
        let mut next_front = Vec::with_capacity(outputs.len());
        for out in outputs {
            match to_f32_flat(out) {
                Ok((_, data)) => next_front.push(data),
                Err(_) => {
                    warn!("GigaAM frontend produced an unreadable state");
                    return;
                }
            }
        }
        self.front = next_front;

        let enc_frames = pre_shape.last().copied().unwrap_or(0);
        if enc_frames == 0 || enc_len == 0 {
            return;
        }

        let step = &models.step;
        let mut input_specs: Vec<anyhow::Result<(rten::NodeId, ValueOrView)>> =
            Vec::with_capacity(4 + self.caches.len());
        input_specs.push(f32_input(
            step,
            "features",
            &[1, enc_dim, enc_frames],
            &pre_encoded,
        ));
        let enc_len_i = [enc_len as i32];
        let position_i = [self.position];
        let cache_valid_i = [self.cache_valid];
        input_specs.push(i32_input(step, "feature_lengths", &[1], &enc_len_i));
        input_specs.push(i32_input(step, "position", &[1], &position_i));
        input_specs.push(i32_input(step, "cache_valid", &[1], &cache_valid_i));
        for (i, cache) in self.caches.iter().enumerate() {
            let shape = schema_shape(&models.json.step_states, i);
            input_specs.push(f32_input(step, &format!("cache_{i}"), &shape, cache));
        }
        let Some(inputs) = inputs_vec(input_specs) else {
            return;
        };
        let ids = output_ids(step);
        let Ok(outputs) = step.run(inputs, &ids, None) else {
            warn!("GigaAM step run failed");
            return;
        };
        let mut outputs = outputs.into_iter();
        let (enc_shape, encoded) = match outputs.next().map(to_f32_flat) {
            Some(Ok(x)) => x,
            _ => {
                warn!("GigaAM step produced no encodings");
                return;
            }
        };
        let enc_valid = match outputs.next().map(to_i32_flat) {
            Some(Ok(v)) => v[0].max(0) as usize,
            _ => {
                warn!("GigaAM step produced no lengths");
                return;
            }
        };
        let position = match outputs.next().map(to_i32_flat) {
            Some(Ok(v)) => v[0],
            _ => self.position,
        };
        let cache_valid = match outputs.next().map(to_i32_flat) {
            Some(Ok(v)) => v[0],
            _ => self.cache_valid,
        };
        let mut next_caches = Vec::with_capacity(outputs.len());
        for out in outputs {
            match to_f32_flat(out) {
                Ok((_, data)) => next_caches.push(data),
                Err(_) => {
                    warn!("GigaAM step produced an unreadable cache");
                    return;
                }
            }
        }
        self.caches = next_caches;
        self.position = position;
        self.cache_valid = cache_valid;

        let t_len = enc_shape.get(2).copied().unwrap_or(0).min(enc_valid);
        self.decode_frames(&encoded, enc_dim, t_len);
    }

    /// Greedy RNNT decode of one encoded packet, one frame at a time.
    fn decode_frames(&mut self, encoded: &[f32], dim: usize, t_len: usize) {
        if t_len == 0 {
            return;
        }
        let models = Arc::clone(&self.models);
        let head_cfg = &models.json.heads[&models.head_name];
        let blank = self.blank_id;
        let max_symbols = self.max_symbols;
        let pred_hidden = head_cfg.pred_hidden;
        let layers = head_cfg.pred_rnn_layers;
        let decoder = &models.decoder;
        let joint = &models.joint;

        let mut t = 0usize;
        let mut repeats = 0u32;
        let mut frame_buf = vec![0f32; dim];
        let mut pred_buf = vec![0f32; pred_hidden];
        while t < t_len {
            if self.prediction.is_none() {
                let (label, hidden): (Vec<i32>, (Vec<f32>, Vec<f32>)) =
                    match (self.previous, &self.hidden) {
                        (Some(prev), Some((h, c))) => (vec![prev as i32], (h.clone(), c.clone())),
                        _ => {
                            let state = vec![0f32; layers * pred_hidden];
                            (vec![blank as i32], (state.clone(), state))
                        }
                    };
                let input_specs: Vec<anyhow::Result<(rten::NodeId, ValueOrView)>> = vec![
                    i32_input(decoder, "x", &[1, 1], &label),
                    f32_input(decoder, "hi", &[1, layers, pred_hidden], &hidden.0),
                    f32_input(decoder, "ci", &[1, layers, pred_hidden], &hidden.1),
                ];
                let Some(inputs) = inputs_vec(input_specs) else {
                    return;
                };
                let ids = output_ids(decoder);
                let Ok(outputs) = decoder.run(inputs, &ids, None) else {
                    warn!("GigaAM decoder run failed");
                    return;
                };
                let mut outputs = outputs.into_iter();
                let g = match outputs.next().map(to_f32_flat) {
                    Some(Ok((_, data))) if data.len() >= pred_hidden => data,
                    _ => {
                        warn!("GigaAM decoder produced no prediction");
                        return;
                    }
                };
                let h2 = match outputs.next().map(to_f32_flat) {
                    Some(Ok((_, data))) => data,
                    _ => {
                        warn!("GigaAM decoder produced no hidden state");
                        return;
                    }
                };
                let c2 = match outputs.next().map(to_f32_flat) {
                    Some(Ok((_, data))) => data,
                    _ => {
                        warn!("GigaAM decoder produced no cell state");
                        return;
                    }
                };
                self.prediction = Some(g);
                self.prediction_hidden = Some((h2, c2));
            }
            let prediction = self.prediction.as_ref().expect("prediction was just set");

            // Layout: the decoder output is (1, 1, pred_hidden) row-major and
            // the joint's `dec` input is (1, pred_hidden, 1) — the same flat
            // data, reinterpreted.
            frame_buf.copy_from_slice(&encoded[t * dim..(t + 1) * dim]);
            pred_buf.copy_from_slice(&prediction[..pred_hidden]);
            let input_specs: Vec<anyhow::Result<(rten::NodeId, ValueOrView)>> = vec![
                f32_input(joint, "enc", &[1, dim, 1], &frame_buf),
                f32_input(joint, "dec", &[1, pred_hidden, 1], &pred_buf),
            ];
            let Some(inputs) = inputs_vec(input_specs) else {
                return;
            };
            let ids = output_ids(joint);
            let Ok(outputs) = joint.run(inputs, &ids, None) else {
                warn!("GigaAM joint run failed");
                return;
            };
            let logits = match outputs.into_iter().next().map(to_f32_flat) {
                Some(Ok((_, data))) => data,
                _ => {
                    warn!("GigaAM joint produced no logits");
                    return;
                }
            };
            let token = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .unwrap_or(blank as usize) as u32;

            if token == blank {
                t += 1;
                repeats = 0;
                continue;
            }
            self.tokens.push(token);
            self.previous = Some(token);
            self.hidden = self.prediction_hidden.take();
            self.prediction = None;
            repeats += 1;
            if repeats >= max_symbols {
                t += 1;
                repeats = 0;
            }
        }
        self.frame_offset += t_len;
    }

    /// New text since the last publish; the unstable tail of a partial is
    /// stripped (gigaam publishes `U+FFFD` there until it settles).
    fn publish(&mut self, final_: bool) -> Option<String> {
        let pieces = &self.models.json.heads[&self.models.head_name].pieces;
        let mut text = String::new();
        for &token in &self.tokens {
            if let Some(piece) = pieces.get(token as usize) {
                text.push_str(piece);
            }
        }
        let text = text.replace('▁', " ").trim_start().to_string();
        let delta = text[self.published.len()..].to_string();
        self.published = text;
        let delta = if final_ {
            delta
        } else {
            delta.trim_end_matches('\u{fffd}').to_string()
        };
        (!delta.is_empty()).then_some(delta)
    }

    fn vad_tick(&mut self) -> Option<Event> {
        if (self.speech_ms as usize) < MIN_SPEECH_MS || self.recent.is_empty() {
            return None;
        }
        let silence_ms = self.trailing_silence_ms();
        if (silence_ms as usize) < UTTERANCE_SILENCE_MS {
            return None;
        }
        // Publish the tail packet before closing the utterance.
        let text = self.finalize();
        let event = (!text.is_empty()).then(|| Event::Final(text));
        self.reset();
        event
    }

    fn trailing_silence_ms(&mut self) -> f32 {
        if self.recent.is_empty() {
            return 0.0;
        }
        let models = Arc::clone(&self.models);
        let vad_mel = &models.vad_mel;
        let frames = vad_mel.frames_for(self.recent.len());
        if frames == 0 {
            return 0.0;
        }
        let count = (frames - 1) * vad_mel.hop_length + vad_mel.n_fft;
        let feats = vad_mel.compute(&self.recent[..count]);
        let vad = &models.vad;
        let frames_i = [frames as i32];
        let Some(inputs) = inputs_vec(vec![
            f32_input(vad, "features", &[1, vad_mel.n_mels, frames], &feats),
            i32_input(vad, "lengths", &[1], &frames_i),
        ]) else {
            return 0.0;
        };
        let ids = output_ids(vad);
        let Ok(outputs) = vad.run(inputs, &ids, None) else {
            return 0.0;
        };
        let Ok((_, logits)) = to_f32_flat(outputs.into_iter().next().expect("vad logits")) else {
            return 0.0;
        };
        let mut steps = 0;
        for &logit in logits.iter().rev() {
            let prob = 1.0 / (1.0 + (-logit).exp());
            if prob >= SILENCE_THRESHOLD {
                break;
            }
            steps += 1;
        }
        (steps as f64 * models.json.vad.step_sec * 1000.0) as f32
    }
}

fn rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    20.0 * rms.max(1e-9).log10()
}

fn append_window(current: &mut Vec<f32>, samples: &[f32], max_samples: usize) {
    current.extend_from_slice(samples);
    if current.len() > max_samples {
        current.drain(..current.len() - max_samples);
    }
}
