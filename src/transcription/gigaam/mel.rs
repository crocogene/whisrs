//! Log-mel front end, matching the model's torchaudio preprocessor:
//! `MelSpectrogram(center=false, htk, norm=None, power=2)` plus
//! `log(clamp(x, 1e-9, 1e9))`.
//!
//! Parity with torchaudio was checked to float32 FFT scatter (max ~6e-4 in
//! the log domain on speech, against a float64 numpy reference; the
//! decoder's per-frame argmax absorbs it). The goldens in
//! `tests/fixtures/gigaam/` pin the exact values the Rust FFT produces.

use num_complex::Complex;
use rustfft::FftPlanner;

use super::bundle::MelConfig;

/// Precomputed window + HTK filterbank + FFT plan for one preprocessor.
pub struct MelFrontend {
    window: Vec<f32>,
    /// `n_mels * n_freqs`, row-major (band-major).
    filterbank: Vec<f32>,
    n_freqs: usize,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    pub n_mels: usize,
    pub n_fft: usize,
    pub hop_length: usize,
}

impl MelFrontend {
    pub fn new(cfg: &MelConfig) -> Self {
        assert_eq!(
            cfg.mel_scale, "htk",
            "only the htk mel scale is implemented"
        );
        assert_eq!(cfg.center, false, "streaming requires center=false");
        assert!(cfg.norm.is_none(), "only norm=None is implemented");
        assert!(
            cfg.win_length == cfg.n_fft,
            "win_length must equal n_fft (the model config does)"
        );

        let n_freqs = cfg.n_fft / 2 + 1;
        let f_max = cfg.f_max.unwrap_or(cfg.sample_rate as f64 / 2.0);

        // torchaudio htk: 2595 * log10(1 + f / 700).
        let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
        let mel_to_hz = |mel: f64| 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0);
        let m_min = hz_to_mel(cfg.f_min);
        let m_max = hz_to_mel(f_max);

        let m_pts: Vec<f64> = (0..cfg.n_mels + 2)
            .map(|i| m_min + (m_max - m_min) * i as f64 / (cfg.n_mels + 1) as f64)
            .collect();
        let f_pts: Vec<f64> = m_pts.iter().copied().map(mel_to_hz).collect();

        let all_freqs: Vec<f64> = (0..n_freqs)
            .map(|i| i as f64 * (cfg.sample_rate as f64 / 2.0) / (n_freqs - 1) as f64)
            .collect();

        // Triangles: rise from f_pts[i] to f_pts[i+1], fall to f_pts[i+2];
        // peaks are 1.0 (norm = None).
        let mut filterbank = vec![0f32; cfg.n_mels * n_freqs];
        for (band, fb_row) in filterbank.chunks_mut(n_freqs).enumerate() {
            for (bin, freq) in all_freqs.iter().enumerate() {
                let lower = (f_pts[band] - freq) / (f_pts[band + 1] - f_pts[band]);
                let upper = (f_pts[band + 2] - freq) / (f_pts[band + 2] - f_pts[band + 1]);
                fb_row[bin] = lower.min(upper).max(0.0) as f32;
            }
        }

        // torchaudio's periodic Hann: w[k] = 0.5 - 0.5 cos(2 pi k / n).
        let window: Vec<f32> = (0..cfg.win_length)
            .map(|k| {
                (0.5 - 0.5 * (2.0 * std::f32::consts::PI * k as f32 / cfg.win_length as f32).cos())
                    as f32
            })
            .collect();

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(cfg.n_fft);

        Self {
            window,
            filterbank,
            n_freqs,
            fft,
            n_mels: cfg.n_mels,
            n_fft: cfg.n_fft,
            hop_length: cfg.hop_length,
        }
    }

    /// Number of mel frames for `samples` audio samples (center=False).
    pub fn frames_for(&self, samples: usize) -> usize {
        samples
            .checked_sub(self.n_fft)
            .map(|rest| rest / self.hop_length + 1)
            .unwrap_or(0)
    }

    /// Log-mel of `wave`, returned mel-major: `out[band * frames + frame]`.
    /// `wave` must hold at least `n_fft` samples.
    pub fn compute(&self, wave: &[f32]) -> Vec<f32> {
        let frames = self.frames_for(wave.len());
        let mut out = vec![0f32; self.n_mels * frames];

        // One frame of real signal as complex, one shared FFT plan.
        let mut buf: Vec<Complex<f32>> = Vec::with_capacity(self.n_fft);
        let mut power = vec![0f32; self.n_freqs];
        for frame in 0..frames {
            let start = frame * self.hop_length;
            buf.clear();
            buf.extend(
                wave[start..start + self.n_fft]
                    .iter()
                    .zip(&self.window)
                    .map(|(&s, &w)| Complex::from(s * w)),
            );
            self.fft.process(&mut buf);
            for (bin, c) in buf.iter().take(self.n_freqs).enumerate() {
                power[bin] = c.re * c.re + c.im * c.im;
            }
            for band in 0..self.n_mels {
                let fb = &self.filterbank[band * self.n_freqs..(band + 1) * self.n_freqs];
                let mut energy = 0f32;
                for (weight, &p) in fb.iter().zip(&power) {
                    energy += weight * p;
                }
                out[band * frames + frame] = energy.clamp(1e-9, 1e9).ln();
            }
        }
        out
    }
}
