//! Downloading the GigaAM weights from Sber's huggingface repo and
//! assembling them around the graph skeleton whisrs ships.
//!
//! The skeleton (see `transcription::gigaam::skeleton`) is written first:
//! its graphs reference `weights.data` beside them, so the download ends
//! with that file — the two safetensors concatenated, nothing more. A file
//! is written as a `.part` of its own (`<name>.<pid>-<id>.part`, so two
//! downloads of one model never share one) and renamed only once it is
//! whole: a cancelled, cut or short download never leaves a model that
//! looks installed, and each removes its own `.part` on every way out but
//! success.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::config::catalog::GigaamModel;
use crate::transcription::gigaam::skeleton;

use super::model::{next_id, DownloadError};

/// Where the GigaAM weights live, by file name.
pub const BASE_URL: &str = "https://huggingface.co/ai-sage/GigaAM-v4/resolve/main";

/// How long a read may stall before the download fails.
pub const STALL: Duration = Duration::from_secs(10);

/// The bundle directory for the model called `name`, in the models folder.
pub fn bundle_dir(models_dir: &Path, name: &str) -> PathBuf {
    models_dir.join(format!("gigaam-{name}"))
}

/// Where download `id` of `file` writes inside `dir` until it is whole.
pub fn part_path(dir: &Path, file: &str, id: u64) -> PathBuf {
    dir.join(format!("{file}.{}-{id}.part", std::process::id()))
}

/// Every path a download of `model` leaves behind until it is whole: one
/// `.part` per weights file, and the one `weights.data` is assembled in.
pub fn part_paths(dir: &Path, model: &GigaamModel, id: u64) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = model
        .weights
        .iter()
        .map(|(file, _)| part_path(dir, file, id))
        .collect();
    paths.push(part_path(dir, "weights.data", id));
    paths
}

/// Whether the bundle for `model` is whole in `dir`: every skeleton file,
/// every weights file at its exact size, and the `weights.data` beside
/// them.
pub fn has_bundle(dir: &Path, model: &GigaamModel) -> bool {
    for (name, _) in skeleton::FILES {
        if !dir.join(name).is_file() {
            return false;
        }
    }
    for (file, size) in model.weights {
        if dir.join(file).metadata().map(|m| m.len()).ok() != Some(*size) {
            return false;
        }
    }
    dir.join("weights.data").is_file()
}

/// Download the weights of `model` into its bundle directory,
/// `dir`/`gigaam-<name>` (`dir` is the models folder); the bundle
/// directory. `on_progress` hears the bytes so far and the total; `cancel`
/// stops it between reads.
pub fn download(
    model: &GigaamModel,
    models_dir: &Path,
    on_progress: impl FnMut(u64, Option<u64>),
    cancel: &AtomicBool,
) -> Result<PathBuf, DownloadError> {
    download_from(BASE_URL, model, models_dir, next_id(), on_progress, cancel)
}

/// [`download`] from `base_url` instead of the huggingface repo, as
/// download `id` (its `.part`s are [`part_paths`]).
pub fn download_from(
    base_url: &str,
    model: &GigaamModel,
    models_dir: &Path,
    id: u64,
    mut on_progress: impl FnMut(u64, Option<u64>),
    cancel: &AtomicBool,
) -> Result<PathBuf, DownloadError> {
    // The bundle lives at one place and one place only, here and in
    // [`has_bundle`]: the models folder, under `gigaam-<name>`.
    let dir = bundle_dir(models_dir, model.name);
    let failed = |why: String| DownloadError::Failed(why);
    skeleton::write_into(&dir)
        .map_err(|e| failed(format!("failed to write the graph skeleton: {e}")))?;
    let total = model.bytes();
    let mut done: u64 = 0;
    for (file, size) in model.weights {
        if cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }
        // Whole already, from a download before: skip it.
        if dir.join(file).metadata().map(|m| m.len()).ok() == Some(*size) {
            done += size;
            on_progress(done, Some(total));
            continue;
        }
        fetch_one(
            base_url,
            file,
            *size,
            &dir,
            id,
            |d, _| on_progress(done + d, Some(total)),
            cancel,
        )?;
        done += size;
        on_progress(done, Some(total));
    }
    let part = part_path(&dir, "weights.data", id);
    let dest = dir.join("weights.data");
    let result = (|| -> Result<(), DownloadError> {
        let mut out = File::create(&part)
            .map_err(|e| failed(format!("failed to create {}: {e}", part.display())))?;
        for (file, size) in model.weights {
            let mut src = File::open(dir.join(file))
                .map_err(|e| failed(format!("failed to read {file}: {e}")))?;
            let copied = io::copy(&mut src, &mut out)
                .map_err(|e| failed(format!("failed to assemble weights.data: {e}")))?;
            if copied != *size {
                return Err(failed(format!("{file} is {copied} bytes, expected {size}")));
            }
        }
        out.sync_all()
            .map_err(|e| failed(format!("failed to assemble weights.data: {e}")))?;
        fs::rename(&part, &dest)
            .map_err(|e| failed(format!("failed to save {}: {e}", dest.display())))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result.map(|_| dir.to_path_buf())
}

/// Fetch one weights file: its `.part` renamed into place once the bytes
/// are all there and the size is the one the model declared.
fn fetch_one(
    base_url: &str,
    file: &str,
    size: u64,
    dir: &Path,
    id: u64,
    mut on_progress: impl FnMut(u64, Option<u64>),
    cancel: &AtomicBool,
) -> Result<(), DownloadError> {
    let failed = |why: String| DownloadError::Failed(why);
    let url = format!("{}/{}", base_url.trim_end_matches('/'), file);
    let client = reqwest::blocking::Client::builder()
        .user_agent("whisrs")
        .connect_timeout(STALL)
        .timeout(STALL)
        .build()
        .map_err(|e| failed(format!("failed to build an HTTP client: {e}")))?;
    let mut response = client
        .get(&url)
        .send()
        .map_err(|e| failed(format!("cannot reach {url}: {e}")))?;
    if !response.status().is_success() {
        return Err(failed(format!(
            "download failed: HTTP {} from {url}",
            response.status()
        )));
    }

    let part = part_path(dir, file, id);
    let dest = dir.join(file);
    let result = (|| -> Result<(), DownloadError> {
        let mut out = File::create(&part)
            .map_err(|e| failed(format!("failed to create {}: {e}", part.display())))?;
        let mut buf = vec![0u8; 64 * 1024];
        let mut done: u64 = 0;
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(DownloadError::Cancelled);
            }
            let n = response
                .read(&mut buf)
                .map_err(|e| failed(format!("download interrupted: {e}")))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .map_err(|e| failed(format!("failed to write {file}: {e}")))?;
            done += n as u64;
            on_progress(done, Some(size));
        }
        if done != size {
            return Err(failed(format!("download ended at {done} of {size} bytes")));
        }
        out.sync_all()
            .map_err(|e| failed(format!("failed to write {file}: {e}")))?;
        fs::rename(&part, &dest)
            .map_err(|e| failed(format!("failed to save {}: {e}", dest.display())))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;

    use super::*;
    use crate::config::catalog::GigaamModel;

    /// A model with tiny weights, so the tests stay cheap.
    fn model() -> GigaamModel {
        GigaamModel {
            name: "test",
            weights: &[("model.safetensors", 2_000), ("vad.safetensors", 100)],
            about: "",
        }
    }

    /// Per-file bytes in request order, each of its file's size.
    fn bodies() -> Vec<Vec<u8>> {
        model()
            .weights
            .iter()
            .map(|(file, size)| {
                let mut bytes = Vec::with_capacity(*size as usize);
                let seed = file.bytes().map(|b| b as u32).sum::<u32>();
                for i in 0..*size {
                    bytes.push(((i as u32 * 31 + seed * 7) % 256) as u8);
                }
                bytes
            })
            .collect()
    }

    /// A server answering as many GETs as a download makes (one per
    /// weights file), each with its body (and its length), or a `status`.
    /// Its base URL and the paths it was asked for, in order.
    fn serve(bodies: Vec<Vec<u8>>, status: u16) -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for i in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let _ = tx.send(line.split_whitespace().nth(1).unwrap_or("").to_string());
                loop {
                    let mut l = String::new();
                    if reader.read_line(&mut l).unwrap() == 0 || l == "\r\n" {
                        break;
                    }
                }
                let body = bodies.get(i).cloned().unwrap_or_default();
                let head = if status == 200 {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 {status} Nope\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                };
                stream.write_all(head.as_bytes()).unwrap();
                if status == 200 {
                    stream.write_all(&body).unwrap();
                }
            }
        });
        (base, rx)
    }

    #[test]
    fn a_whole_download_assembles_weights_data() {
        let bodies = bodies();
        let (base, asked) = serve(bodies.clone(), 200);
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path();
        let bundle = bundle_dir(models, model().name);
        let mut seen = Vec::new();
        let saved = download_from(
            &base,
            &model(),
            models,
            1,
            |done, total| seen.push((done, total)),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(saved, bundle);
        assert_eq!(asked.recv().unwrap(), "/model.safetensors");
        assert_eq!(asked.recv().unwrap(), "/vad.safetensors");
        assert!(has_bundle(&bundle, &model()));
        // The skeleton is there, the weights are there, and weights.data
        // is the concatenation.
        for (name, _) in skeleton::FILES {
            assert!(bundle.join(name).is_file(), "{name}");
        }
        let mut want = bodies[0].clone();
        want.extend(&bodies[1]);
        assert_eq!(fs::read(bundle.join("weights.data")).unwrap(), want);
        assert_eq!(seen.last(), Some(&(model().bytes(), Some(model().bytes()))));
    }

    /// A second download skips the weights already whole, and still ends
    /// with a whole bundle.
    #[test]
    fn a_download_skips_whole_files() {
        let bodies = bodies();
        let (base, asked) = serve(vec![bodies[1].clone()], 200);
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path();
        let bundle = bundle_dir(models, model().name);
        fs::create_dir_all(&bundle).unwrap();
        fs::write(bundle.join("model.safetensors"), &bodies[0]).unwrap();
        download_from(
            &base,
            &model(),
            models,
            5,
            |_, _| {},
            &AtomicBool::new(false),
        )
        .unwrap();
        // Only the second file was fetched.
        assert_eq!(asked.recv().unwrap(), "/vad.safetensors");
        assert!(has_bundle(&bundle, &model()));
    }

    #[test]
    fn a_short_download_fails_and_leaves_nothing() {
        let (base, _asked) = serve(vec![vec![7u8; 100]], 200);
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path();
        let bundle = bundle_dir(models, model().name);
        let result = download_from(
            &base,
            &model(),
            models,
            2,
            |_, _| {},
            &AtomicBool::new(false),
        );
        assert!(
            matches!(result, Err(DownloadError::Failed(_))),
            "{result:?}"
        );
        let left: Vec<String> = fs::read_dir(&bundle)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        // The skeleton stays (it is not a download), no weights or `.part`s do.
        assert!(!left.iter().any(|n| n.contains(".part")), "{left:?}");
        assert!(
            !left.iter().any(|n| n.ends_with(".safetensors")),
            "{left:?}"
        );
        assert!(!bundle.join("weights.data").exists());
    }

    #[test]
    fn a_404_fails_and_leaves_nothing() {
        let (base, _asked) = serve(Vec::new(), 404);
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path();
        let bundle = bundle_dir(models, model().name);
        let result = download_from(
            &base,
            &model(),
            models,
            3,
            |_, _| {},
            &AtomicBool::new(false),
        );
        match result {
            Err(DownloadError::Failed(why)) => assert!(why.contains("404"), "{why}"),
            other => panic!("{other:?}"),
        }
        assert!(bundle.join("model.json").is_file());
        assert!(!bundle.join("model.safetensors").exists());
        assert!(!bundle.join("weights.data").exists());
    }

    #[test]
    fn part_paths_are_per_download() {
        let dir = tempfile::tempdir().unwrap();
        let a = part_paths(dir.path(), &model(), 1);
        let b = part_paths(dir.path(), &model(), 2);
        assert_eq!(a.len(), model().weights.len() + 1);
        for (x, y) in a.iter().zip(&b) {
            assert_ne!(x, y);
        }
        assert_ne!(next_id(), next_id());
    }
}
