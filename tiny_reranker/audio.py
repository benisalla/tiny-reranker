"""
Audio front end, written by hand: waveform -> log-mel spectrogram (the "picture" the audio reranker reads).
Same features as tiny-embedder (so its stored Clotho log-mels and raw waveforms give the same input):

    wave (L,) 16 kHz --STFT 512 / 25 ms window / 10 ms hop--> power (F, T) --64 HTK mel filters, 0-8 kHz-->
    log(mel + 1e-6) --(x - mean) / std--> average every time_pool frames (25 frames / s) --crop / pad--> (n_mels, n_frames)
"""
import math

import numpy as np
import torch
from torch.nn import functional as F


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filters(sample_rate, n_fft, n_mels, f_min=0.0, f_max=8000.0):
    """
        Triangular filters, evenly spaced on the mel scale (HTK formula), peak 1.

        Tensor          Type            Shape
        ===========================================================================
        output          float           (F, n_mels)     F = n_fft // 2 + 1
        ===========================================================================
    """
    freqs = np.linspace(0, sample_rate // 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    up = (freqs[:, None] - lo) / (mid - lo)
    down = (hi - freqs[:, None]) / (hi - mid)
    return torch.from_numpy(np.maximum(0, np.minimum(up, down)).astype(np.float32))


def raw_log_mel(wave, cfg):
    """(L,) waveform at cfg.sample_rate -> (n_mels, 1 + L // hop) natural-log mel, before normalisation."""
    wave = torch.as_tensor(wave, dtype=torch.float32)
    window = torch.hann_window(cfg.win_length)
    spec = torch.stft(wave, cfg.n_fft, cfg.hop_length, cfg.win_length, window, center=True, return_complex=True)
    mel = mel_filters(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max).T @ (spec.abs() ** 2)
    return torch.log(mel + 1e-6)


def pool_and_fit(mel, cfg):
    """
        Normalise, average every time_pool frames, crop or zero-pad (zero = the mean) to n_frames.

        Tensor          Type            Shape
        ===========================================================================
        mel             float           (n_mels, T)     raw log-mel, 100 frames / s
        ---------------------------------------------------------------------------
        output          float           (n_mels, n_frames)
        ===========================================================================
    """
    x = (torch.as_tensor(mel, dtype=torch.float32) - cfg.mel_mean) / cfg.mel_std
    T = x.size(-1) // cfg.time_pool * cfg.time_pool
    if T == 0:
        x = F.pad(x, (0, cfg.time_pool - x.size(-1)))
        T = cfg.time_pool
    x = x[:, :T].reshape(x.size(0), -1, cfg.time_pool).mean(-1)
    n = cfg.n_frames
    return x[:, :n] if x.size(-1) >= n else F.pad(x, (0, n - x.size(-1)))


def log_mel(wave, cfg):
    """(L,) mono waveform at cfg.sample_rate -> (n_mels, n_frames): what the audio reranker reads."""
    return pool_and_fit(raw_log_mel(wave, cfg), cfg)


def resample(wave, sr, target):
    """Polyphase resampling of a 1-D numpy waveform."""
    if sr == target:
        return np.asarray(wave, dtype=np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), int(target))
    return resample_poly(wave, target // g, sr // g).astype(np.float32)


def load_audio(path, sample_rate):
    """A file -> mono float32 waveform at sample_rate."""
    import soundfile as sf
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(wave.mean(1), sr, sample_rate)
