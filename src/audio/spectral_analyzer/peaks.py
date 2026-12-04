"""Time-integrated Welch PSD, sub-bin peak interpolation, and binaural beat pairing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy import fft as sp_fft
from scipy import signal

from .transforms import _EPS, _make_window


@dataclass(frozen=True)
class SpectrumSlice:
    """High-resolution Left/Right integrated spectrum over a time window."""

    frequencies_hz: NDArray[np.float64]
    left_db: NDArray[np.float32]
    right_db: NDArray[np.float32]
    left_snr_db: NDArray[np.float32]
    right_snr_db: NDArray[np.float32]


@dataclass(frozen=True)
class BinauralPeakPair:
    """Detected binaural carrier pair with sub-bin frequency precision."""

    freq_left_hz: float
    freq_right_hz: float
    beat_hz: float
    amp_left_db: float
    amp_right_db: float
    snr_db: float


def _sliding_median_1d(arr: NDArray[np.float32], k: int) -> NDArray[np.float32]:
    if arr.size < 3:
        return np.zeros_like(arr, dtype=np.float32)
    k = max(5, int(k))
    if k % 2 == 0:
        k += 1
    k = min(k, arr.size if arr.size % 2 == 1 else max(3, arr.size - 1))
    half = k // 2
    padded = np.pad(arr, (half, half), mode="edge")
    windows = sliding_window_view(padded, window_shape=k)
    return np.partition(windows, half, axis=-1)[:, half].astype(np.float32)


def compute_welch_spectrum_lr(
    audio: NDArray[np.float64],
    sample_rate: float,
    *,
    window_size: int = 16384,
    zero_pad_factor: int = 2,
    overlap: float = 0.75,
    window_name: str = "blackmanharris",
    kaiser_beta: float = 12.0,
    snr_median_bins: int = 41,
    floor_db: float = -140.0,
) -> SpectrumSlice:
    """Compute time-averaged (Welch) magnitude spectrum for Left and Right channels.

    Uses zero-copy ``sliding_window_view`` and batched multi-threaded
    ``scipy.fft.rfft(..., workers=-1)`` across both stereo channels simultaneously.
    """
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] < 16:
        empty = np.zeros(0, dtype=np.float64)
        empty32 = np.zeros(0, dtype=np.float32)
        return SpectrumSlice(empty, empty32, empty32, empty32, empty32)

    nperseg = min(max(64, int(window_size)), audio.shape[1])
    n_fft = int(nperseg * max(1, int(zero_pad_factor)))
    noverlap = int(round(nperseg * float(np.clip(overlap, 0.0, 0.95))))
    hop = max(1, nperseg - min(noverlap, nperseg - 1))
    win = _make_window(window_name, nperseg, kaiser_beta).astype(np.float32)
    win_sum = max(float(np.sum(win)), _EPS)

    # Zero-copy stereo frames: (2, n_frames, nperseg)
    audio32 = np.asarray(audio, dtype=np.float32)
    frames = sliding_window_view(audio32, window_shape=nperseg, axis=1)[:, ::hop, :]
    windowed = frames * (win * np.float32(2.0 / win_sum))[None, None, :]
    spec = sp_fft.rfft(windowed, n=n_fft, axis=-1, workers=-1)  # (2, n_frames, F)

    # Mean squared magnitude across time frames -> peak sine amplitude
    power = np.mean(spec.real * spec.real + spec.imag * spec.imag, axis=1)  # (2, F)
    amp = np.sqrt(np.maximum(power, np.float32(0.0)))
    if amp.shape[1] > 0:
        amp[:, 0] *= np.float32(0.5)
        if n_fft % 2 == 0 and amp.shape[1] > 1:
            amp[:, -1] *= np.float32(0.5)

    freqs = sp_fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    db = np.maximum(
        np.float32(20.0) * np.log10(np.maximum(amp, np.float32(_EPS))),
        np.float32(floor_db),
    ).astype(np.float32)
    left_db = db[0]
    right_db = db[1]

    l_floor = _sliding_median_1d(left_db, snr_median_bins)
    r_floor = _sliding_median_1d(right_db, snr_median_bins)

    return SpectrumSlice(
        frequencies_hz=freqs,
        left_db=left_db,
        right_db=right_db,
        left_snr_db=(left_db - l_floor).astype(np.float32),
        right_snr_db=(right_db - r_floor).astype(np.float32),
    )


def _parabolic_peak_interp(
    freqs: NDArray[np.float64],
    db_vals: NDArray[np.floating],
    idx: int,
) -> Tuple[float, float]:
    """Sub-bin quadratic interpolation around bin ``idx`` in log-magnitude."""
    if idx <= 0 or idx >= len(db_vals) - 1:
        return float(freqs[idx]), float(db_vals[idx])
    y0 = float(db_vals[idx - 1])
    y1 = float(db_vals[idx])
    y2 = float(db_vals[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(freqs[idx]), y1
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    df = float(freqs[idx + 1] - freqs[idx])
    peak_freq = float(freqs[idx]) + delta * df
    peak_val = y1 - 0.25 * (y0 - y2) * delta
    return peak_freq, peak_val


def _find_channel_peaks(
    freqs: NDArray[np.float64],
    db_vals: NDArray[np.float32],
    snr_vals: NDArray[np.float32],
    f_min_hz: float,
    f_max_hz: float,
    min_snr_db: float,
    min_amp_db: float = -115.0,
    max_peaks: int = 32,
) -> List[Tuple[float, float, float]]:
    """Return list of ``(freq_hz, amp_db, snr_db)`` peaks in ``[f_min_hz, f_max_hz]``."""
    if freqs.size < 3:
        return []
    df = max(1e-9, float(freqs[1] - freqs[0]))
    min_dist = max(2, int(round(1.0 / df)))
    peaks, _ = signal.find_peaks(snr_vals, height=float(min_snr_db), distance=min_dist)

    results: List[Tuple[float, float, float]] = []
    for p in peaks:
        f_hz = float(freqs[p])
        if f_hz < f_min_hz or f_hz > f_max_hz:
            continue
        interp_f, interp_db = _parabolic_peak_interp(freqs, db_vals, int(p))
        if interp_db < float(min_amp_db):
            continue
        results.append((interp_f, interp_db, float(snr_vals[p])))

    results.sort(key=lambda item: item[2], reverse=True)
    return results[:max_peaks]


def detect_binaural_pairs(
    spectrum: SpectrumSlice,
    *,
    f_min_hz: float = 20.0,
    f_max_hz: float = 1500.0,
    min_snr_db: float = 8.0,
    min_beat_hz: float = 0.0,
    max_beat_hz: float = 45.0,
    max_pairs: int = 24,
) -> List[BinauralPeakPair]:
    """Match detected Left and Right spectral peaks into binaural carrier pairs."""
    l_peaks = _find_channel_peaks(
        spectrum.frequencies_hz,
        spectrum.left_db,
        spectrum.left_snr_db,
        f_min_hz,
        f_max_hz,
        min_snr_db,
    )
    r_peaks = _find_channel_peaks(
        spectrum.frequencies_hz,
        spectrum.right_db,
        spectrum.right_snr_db,
        f_min_hz,
        f_max_hz,
        min_snr_db,
    )

    used_r = set()
    pairs: List[BinauralPeakPair] = []
    for lf, la, lsnr in l_peaks:
        best_j = None
        best_diff = None
        for j, (rf, ra, rsnr) in enumerate(r_peaks):
            if j in used_r:
                continue
            diff = abs(lf - rf)
            if diff < min_beat_hz or diff > max_beat_hz:
                continue
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_j = j
        if best_j is not None:
            used_r.add(best_j)
            rf, ra, rsnr = r_peaks[best_j]
            pairs.append(
                BinauralPeakPair(
                    freq_left_hz=lf,
                    freq_right_hz=rf,
                    beat_hz=abs(lf - rf),
                    amp_left_db=la,
                    amp_right_db=ra,
                    snr_db=min(lsnr, rsnr),
                )
            )

    pairs.sort(key=lambda p: p.snr_db, reverse=True)
    return pairs[:max_pairs]
