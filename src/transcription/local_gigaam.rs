//! Local GigaAM backend: the contrib GigaAM sidecar, batch and streaming.
//!
//! The sidecar (`contrib/asr-sidecars/gigaam/`) loads GigaAM `v4_rnnt` and
//! the GigaAM VAD once and serves two endpoints over one base URL:
//!
//! - `POST {url}/transcribe` — the same multipart contract as the generic
//!   `asr-sidecar` backend, answered with `{"text": ...}` or a
//!   `verbose_json` body whose segments carry the GigaAM VAD's long-form
//!   timings. Used for batch dictation and recordings.
//! - `WS {url}/stream` — binary frames of little-endian i16 PCM in, JSON
//!   events out (`partial` text so far, `final` per utterance). The sidecar
//!   gates silence on a level check, runs `v4_rnnt` streaming, and ends an
//!   utterance when the VAD sees enough trailing silence, so `final` texts
//!   arrive as complete phrases while the speaker talks.
//!
//! The RNNT decoder has no prompt or hotword channel: `sends_prompt` is
//! false, and `[general] prompt`/vocabulary are dropped on the way to the
//! wire (the config gate warns about that).

use std::time::Duration;

use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite;
use tracing::{debug, error, info, warn};

use crate::audio::AudioChunk;

use super::asr_sidecar::parse_sidecar_segments;
use super::{
    StreamText, TranscriptionBackend, TranscriptionConfig, segments_by_phrase,
};

/// Base URL of the sidecar (`[local-gigaam] url`), without a path.
const DEFAULT_URL: &str = "http://127.0.0.1:8767";

/// How long a stream may stay silent before the read side gives up. The
/// sidecar sends nothing while the VAD holds an utterance over silence, so
/// this bounds a hung server, not a pause in speech.
const STREAM_READ_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Deserialize)]
struct StreamEvent {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    message: String,
}

#[derive(Debug, Deserialize)]
struct PlainReply {
    #[serde(default)]
    text: String,
}

pub struct GigaamBackend {
    /// `[local-gigaam] url`, the sidecar's base URL.
    url: String,
    /// `[local-gigaam] model`, sent as the request's model so a sidecar on
    /// another model refuses instead of silently answering with its own.
    model: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

impl GigaamBackend {
    pub fn new(url: String, model: String, api_key: Option<String>) -> Self {
        Self {
            url: url.trim().trim_end_matches('/').to_string(),
            model,
            api_key,
            client: reqwest::Client::new(),
        }
    }

    /// The transcription endpoint: `{url}/transcribe`.
    fn transcribe_url(&self) -> String {
        format!("{}/transcribe", self.url)
    }

    /// The streaming endpoint: `{url}/stream`, the URL scheme upgraded.
    fn stream_url(&self) -> String {
        let ws = if let Some(rest) = self.url.strip_prefix("https://") {
            format!("wss://{rest}")
        } else if let Some(rest) = self.url.strip_prefix("http://") {
            format!("ws://{rest}")
        } else {
            self.url.clone()
        };
        format!("{ws}/stream")
    }

    fn multipart(
        &self,
        audio: &[u8],
        config: &TranscriptionConfig,
        verbose: bool,
    ) -> reqwest::multipart::Form {
        let file_part = reqwest::multipart::Part::bytes(audio.to_vec())
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .expect("audio/wav is a valid mime type");
        let mut form = reqwest::multipart::Form::new()
            .part("file", file_part)
            .text("model", self.model.clone());
        if verbose {
            form = form.text("response_format", "verbose_json");
        }
        if config.language != "auto" {
            form = form.text("language", config.language.clone());
        }
        form
    }

    /// One POST, answered with the body or an error carrying the sidecar's
    /// own message (`detail`, as FastAPI sends it).
    async fn post(
        &self,
        audio: &[u8],
        config: &TranscriptionConfig,
        verbose: bool,
    ) -> anyhow::Result<String> {
        let url = self.transcribe_url();
        debug!(
            "sending {} bytes to GigaAM sidecar (model={}, language={})",
            audio.len(),
            self.model,
            config.language
        );
        let mut request = self.client.post(url);
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let response = request
            .multipart(self.multipart(audio, config, verbose))
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("GigaAM sidecar at {} unreachable: {e}", self.url))?;
        let status = response.status();
        let body = response.text().await.map_err(|e| {
            anyhow::anyhow!("GigaAM sidecar closed the connection mid-reply: {e}")
        })?;
        if !status.is_success() {
            let detail = serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|value| {
                    value
                        .get("detail")
                        .map(|detail| match detail {
                            serde_json::Value::String(text) => text.clone(),
                            other => other.to_string(),
                        })
                })
                .unwrap_or_else(|| body.clone());
            anyhow::bail!("GigaAM sidecar answered {}: {detail}", status);
        }
        Ok(body)
    }

    /// `{"text": ...}` out of a plain answer.
    fn plain_text(body: &str) -> anyhow::Result<String> {
        let reply: PlainReply = serde_json::from_str(body)
            .map_err(|e| anyhow::anyhow!("GigaAM sidecar sent an unreadable answer: {e}"))?;
        Ok(reply.text.trim().to_string())
    }
}

#[async_trait]
impl TranscriptionBackend for GigaamBackend {
    async fn transcribe(
        &self,
        audio: &[u8],
        config: &TranscriptionConfig,
    ) -> anyhow::Result<String> {
        let body = self.post(audio, config, false).await?;
        Self::plain_text(&body)
    }

    async fn transcribe_segments(
        &self,
        audio: &[u8],
        config: &TranscriptionConfig,
    ) -> anyhow::Result<super::Transcript> {
        let body = self.post(audio, config, true).await?;
        match parse_sidecar_segments(&body)? {
            Some(transcript) => Ok(transcript),
            // A body with text and no timings: the sidecar answered plain or
            // heard nothing per phrase, so cut the chunk at pauses and send
            // each phrase alone, like the text-only backends.
            None => {
                warn!("GigaAM sidecar sent no timings; transcribing per phrase");
                segments_by_phrase(self, audio, config).await
            }
        }
    }

    async fn transcribe_stream(
        &self,
        mut audio_rx: mpsc::Receiver<AudioChunk>,
        text_tx: mpsc::Sender<String>,
        _config: &TranscriptionConfig,
    ) -> anyhow::Result<()> {
        // No prompt or language channel on the wire.
        let url = self.stream_url();
        info!("connecting to the GigaAM sidecar at {url}");
        let request = tungstenite::http::Request::builder()
            .uri(&url)
            .header(
                "Sec-WebSocket-Key",
                tungstenite::handshake::client::generate_key(),
            )
            .header("Sec-WebSocket-Version", "13")
            .header("Host", "localhost")
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .body(())?;
        let (ws_stream, _) = tokio_tungstenite::connect_async(request).await?;
        let (mut ws_sink, mut ws_source) = ws_stream.split();
        info!("connected to the GigaAM sidecar");

        let send_task = tokio::spawn(async move {
            while let Some(chunk) = audio_rx.recv().await {
                let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_le_bytes()).collect();
                if ws_sink
                    .send(tungstenite::Message::Binary(bytes.into()))
                    .await
                    .is_err()
                {
                    error!("GigaAM WebSocket send failed — connection may be closed");
                    break;
                }
            }
            // The recording ended: publish whatever the decoder still holds.
            debug!("sending end to the GigaAM sidecar");
            ws_sink
                .send(tungstenite::Message::Text(
                    r#"{"type":"end"}"#.to_string().into(),
                ))
                .await
                .ok();
        });

        while let Ok(Some(message)) =
            tokio::time::timeout(STREAM_READ_TIMEOUT, ws_source.next()).await
        {
            match message {
                Ok(tungstenite::Message::Text(text)) => {
                    let event: StreamEvent = match serde_json::from_str(&text) {
                        Ok(event) => event,
                        Err(e) => {
                            debug!("unparsed sidecar message: {e}: {text}");
                            continue;
                        }
                    };
                    match event.kind.as_str() {
                        "final" => {
                            let transcript = event.text.trim().to_string();
                            if !transcript.is_empty() {
                                debug!("gigaam final: {transcript}");
                                text_tx.send(transcript).await.ok();
                            }
                        }
                        "partial" => debug!("gigaam partial: {}", event.text),
                        "speech_start" | "ready" | "ping" => {}
                        "error" => {
                            anyhow::bail!("GigaAM sidecar stream error: {}", event.message)
                        }
                        other => debug!("unhandled GigaAM stream event: {other}"),
                    }
                }
                Ok(tungstenite::Message::Close(_)) => {
                    info!("GigaAM stream closed by the sidecar");
                    break;
                }
                Ok(_) => {}
                Err(e) => anyhow::bail!("GigaAM stream read failed: {e}"),
            }
        }

        send_task.await.ok();
        info!("GigaAM stream finished");
        Ok(())
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    // The RNNT decoder takes no prompt; the config gate warns that
    // [general] prompt is dropped.
    fn sends_prompt(&self, _config: &TranscriptionConfig) -> bool {
        false
    }

    // Trimmed final utterances, one per VAD endpoint.
    fn stream_text(&self) -> StreamText {
        StreamText::Phrases
    }

    fn max_segment_chunk_secs(&self, _config: &TranscriptionConfig) -> Option<u32> {
        Some(super::UPLOAD_CHUNK_SECS)
    }
}
