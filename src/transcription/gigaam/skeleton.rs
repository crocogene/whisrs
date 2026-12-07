//! The v4-rnnt graph skeleton that ships with whisrs.
//!
//! `contrib/gigaam/export.py --from-hf` wrote these graphs with every
//! weight that matches the official safetensors of
//! huggingface.co/ai-sage/GigaAM-v4 externalized: the tensor references
//! `model.safetensors.data` / `vad.safetensors.data` beside them, which is
//! the downloaded file itself under the `.data` name RTen accepts for
//! external data (see [`crate::config::setup::gigaam`]). A weight that is
//! only the transpose of its source gets a Transpose node over the
//! external tensor, which RTen folds away at load. What stays in the
//! graphs: the shapes and code, weights RTen could not take from the
//! safetensors (code-derived constants, the decoders' fused LSTM weights,
//! the rotary tables), stored as fp16 where that is lossless — RTen
//! widens fp16 back to fp32 at load.

use std::{fs, io, path::Path};

/// The bundle directory name under the models folder.
pub const NAME: &str = "v4-rnnt";

/// Every skeleton file, by name.
pub static FILES: &[(&str, &[u8])] = &[
    ("model.json", include_bytes!("bundles/v4-rnnt/model.json")),
    (
        "rnnt_320ms_stream_frontend.onnx",
        include_bytes!("bundles/v4-rnnt/rnnt_320ms_stream_frontend.onnx"),
    ),
    (
        "rnnt_320ms_stream_step.onnx",
        include_bytes!("bundles/v4-rnnt/rnnt_320ms_stream_step.onnx"),
    ),
    (
        "rnnt_320ms_e2e_decoder.onnx",
        include_bytes!("bundles/v4-rnnt/rnnt_320ms_e2e_decoder.onnx"),
    ),
    (
        "rnnt_320ms_e2e_joint.onnx",
        include_bytes!("bundles/v4-rnnt/rnnt_320ms_e2e_joint.onnx"),
    ),
    (
        "rnnt_320ms_raw_decoder.onnx",
        include_bytes!("bundles/v4-rnnt/rnnt_320ms_raw_decoder.onnx"),
    ),
    (
        "rnnt_320ms_raw_joint.onnx",
        include_bytes!("bundles/v4-rnnt/rnnt_320ms_raw_joint.onnx"),
    ),
    ("vad.onnx", include_bytes!("bundles/v4-rnnt/vad.onnx")),
];

/// Write the skeleton into `dir`, overwriting what is there.
pub fn write_into(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    for (name, bytes) in FILES {
        fs::write(dir.join(name), bytes)?;
    }
    Ok(())
}
