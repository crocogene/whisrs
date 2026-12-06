//! The exported model bundle: `model.json` plus the ONNX graphs beside it.
//!
//! Written by `contrib/gigaam/export.py`. Everything the backend needs to
//! run without gigaam's Python is in the JSON: mel parameters, streaming
//! context, per-head vocabularies, and the graph file names.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

pub const BUNDLE_FORMAT: &str = "whisrs-gigaam-rten/1";

#[derive(Debug, Clone, Deserialize)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub center: bool,
    #[serde(default = "default_mel_scale")]
    pub mel_scale: String,
    #[serde(default)]
    pub norm: Option<String>,
    #[serde(default)]
    pub f_min: f64,
    #[serde(default)]
    pub f_max: Option<f64>,
}

fn default_mel_scale() -> String {
    "htk".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Head {
    pub pieces: Vec<String>,
    pub blank_id: u32,
    pub max_symbols: u32,
    pub pred_hidden: usize,
    pub pred_rnn_layers: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Files {
    pub frontend: String,
    pub step: String,
    pub vad: String,
    pub decoder: BTreeMap<String, String>,
    pub joint: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorSchema {
    pub shape: Vec<i64>,
    #[serde(default = "default_dtype")]
    pub dtype: String,
}

fn default_dtype() -> String {
    "float32".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct VadConfig {
    pub mel: MelConfig,
    pub subsampling_factor: u32,
    pub step_sec: f64,
    pub window_sec: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelJson {
    pub format: String,
    pub model_name: String,
    pub future_context_ms: u32,
    pub chunk_frames: u32,
    pub left_context_frames: u32,
    pub subsampling_factor: u32,
    pub frame_shift_ms: f64,
    pub encoder_dim: usize,
    pub mel: MelConfig,
    pub heads: BTreeMap<String, Head>,
    pub head_order: Vec<String>,
    pub files: Files,
    pub frontend_states: Vec<TensorSchema>,
    pub step_states: Vec<TensorSchema>,
    pub vad: VadConfig,
}

impl ModelJson {
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let path = dir.join("model.json");
        let json: Self = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| {
            anyhow::anyhow!(
                "cannot read {}: {e}. Export a bundle with contrib/gigaam/export.py",
                path.display()
            )
        })?)?;
        if json.format != BUNDLE_FORMAT {
            anyhow::bail!(
                "{} has format {}, expected {BUNDLE_FORMAT}; re-export with contrib/gigaam/export.py",
                path.display(),
                json.format
            );
        }
        Ok(json)
    }

    pub fn graph_path(&self, dir: &Path, file: &str) -> PathBuf {
        dir.join(file)
    }
}
