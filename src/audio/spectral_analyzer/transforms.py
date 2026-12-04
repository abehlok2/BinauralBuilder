"""High-resolution spectral transforms for subtle binaural signal analysis.

All functions are pure NumPy/SciPy (Qt-free) and operate on channel-major
``(2, frames)`` audio anchored to an absolute start time in seconds.

Performance notes:
- Framing uses zero-copy ``numpy.lib.stride_tricks.sliding_window_view``.
- FFTs use multi-threaded ``scipy.fft.rfft(..., workers=-1)`` batched across
  stereo channels when both L and R are needed.
- Frequency cropping happens immediately after the FFT before nonlinear
  operations (``log10``, ``angle``, sliding-median SNR, reassignment).
- Bulk magnitude transforms compute in ``float32``; phase/IPD and Zoom-CZT
  retain ``float64`` for high numerical precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy import fft as sp_fft
from scipy import ndimage, signal

MODE_STFT = "stft"
MODE_REASSIGNED = "reassigned"
MODE_LOCAL_SNR = "local_snr"
MODE_PHASE = "phase"
MODE_IPD = "ipd"
MODE_COHERENCE = "coherence"
MODE_ZOOM_CZT = "zoom_czt"

ALL_MODES = (
    MODE_STFT,
    MODE_REASSIGNED,
    MODE_LOCAL_SNR,
    MODE_PHASE,
    MODE_IPD,
    MODE_COHERENCE,
    MODE_ZOOM_CZT,
)

MODE_LABELS = {
    MODE_STFT: "STFT Magnitude (dBFS)",
    MODE_REASSIGNED: "Reassigned (Ultra-Sharp)",
    MODE_LOCAL_SNR: "Local SNR (Noise-Subtracted)",
    MODE_PHASE: "Phase Spectrogram (rad)",
    MODE_IPD: "Interaural Phase Diff (IPD)",
    MODE_COHERENCE: "Interaural Coherence (MSC)",
    MODE_ZOOM_CZT: "Zoom-CZT (Ultra-Fine Band)",
}

CHANNEL_LR_DUAL = "lr_dual"
CHANNEL_LEFT = "left"
CHANNEL_RIGHT = "right"
CHANNEL_MID = "mid"
CHANNEL_SIDE = "side"

CHANNEL_LABELS = {
    CHANNEL_LR_DUAL: "L/R Dual Overlay",
    CHANNEL_LEFT: "Left (L)",
    CHANNEL_RIGHT: "Right (R)",
    CHANNEL_MID: "Mid (L+R)",
    CHANNEL_SIDE: "Side (L-R)",
}

WINDOW_OPTIONS = ("blackmanharris", "kaiser", "hann", "flattop")
WINDOW_SIZES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
ZERO_PAD_FACTORS = (1, 2, 4, 8)
OVERLAP_OPTIONS = (0.5, 0.75, 0.875, 0.9375)

_EPS = 1e-12
_EPS32 = np.float32(1e-12)


@dataclass(frozen=True)
class AnalysisConfig:
    """Parameters controlling a high-resolution spectral transform."""

    mode: str = MODE_STFT
    channel: str = CHANNEL_LR_DUAL
    window_size: int = 8192
    zero_pad_factor: int = 2
    overlap: float = 0.75
    window_name: str = "blackmanharris"
    kaiser_beta: float = 12.0
    freq_min_hz: float = 0.0
    freq_max_hz: float = 1000.0
    snr_median_bins: int = 31
    coherence_smooth_frames: int = 7
    czt_bins: int = 512
    floor_db: float = -140.0


@dataclass
class SpectrogramResult:
    """Computed time-frequency matrix with axis metadata and display defaults."""

    frequencies_hz: NDArray[np.float64]
    times_s: NDArray[np.float64]
    values: NDArray[np.float32]
    right_values: Optional[NDArray[np.float32]]
    mode: str
    channel: str
    unit: str
    suggested_vmin: float
    suggested_vmax: float


def _make_window(name: str, length: int, kaiser_beta: float = 12.0) -> NDArray[np.float64]:
    length = max(16, int(length))
    key = (name or "blackmanharris").lower()
    if key == "kaiser":
        return signal.windows.kaiser(length, beta=float(kaiser_beta), sym=False)
    if key == "hann":
        return signal.windows.hann(length, sym=False)
    if key == "flattop":
        return signal.windows.flattop(length, sym=False)
    return signal.windows.blackmanharris(length, sym=False)


def _select_mono_channel(audio: NDArray[np.float64], channel: str) -> NDArray[np.float64]:
    if channel == CHANNEL_LEFT:
        return audio[0]
    if channel == CHANNEL_RIGHT:
        return audio[1]
    if channel == CHANNEL_SIDE:
        return 0.5 * (audio[0] - audio[1])
    return 0.5 * (audio[0] + audio[1])


def _freq_slice_bounds(
    n_fft: int,
    sample_rate: float,
    f_min: float,
    f_max: float,
    margin_bins: int = 0,
) -> Tuple[int, int, NDArray[np.float64]]:
    """Compute ``[i0, i1)`` bin bounds for ``[f_min, f_max]`` without building full masks."""
    n_bins = n_fft // 2 + 1
    df = float(sample_rate) / float(n_fft)
    lo = max(0.0, float(f_min))
    hi = float(f_max) if float(f_max) > lo else 0.5 * float(sample_rate)
    i0 = max(0, int(np.floor(lo / df)) - margin_bins)
    i1 = min(n_bins, int(np.ceil(hi / df)) + 1 + margin_bins)
    if i1 <= i0:
        i0, i1 = 0, n_bins
    freqs = np.arange(i0, i1, dtype=np.float64) * df
    return i0, i1, freqs


def _stft_batched(
    channels_2d: NDArray[np.floating],
    sample_rate: float,
    window: NDArray[np.float64],
    n_fft: int,
    hop: int,
    *,
    time_offset_s: float = 0.0,
    f_min: float = 0.0,
    f_max: float = 0.0,
    margin_bins: int = 0,
    use_float32: bool = True,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complexfloating]]:
    """Batched multi-threaded STFT returning ``(freqs, times, zxx)``.

    ``channels_2d`` has shape ``(C, N)``; returned ``zxx`` has shape ``(C, F_crop, T)``.
    """
    nperseg = len(window)
    hop = max(1, int(hop))
    c_count, n_samples = channels_2d.shape
    dtype = np.float32 if use_float32 else np.float64

    # Pad with zeros on both sides (matching boundary='zeros')
    pad = nperseg // 2
    if n_samples < nperseg:
        total_len = nperseg + 2 * pad
        padded = np.zeros((c_count, total_len), dtype=dtype)
        padded[:, pad : pad + n_samples] = channels_2d.astype(dtype, copy=False)
    else:
        padded = np.pad(
            channels_2d.astype(dtype, copy=False),
            ((0, 0), (pad, pad)),
            mode="constant",
        )

    # Zero-copy strided frame view: (C, n_frames, nperseg)
    frames = sliding_window_view(padded, window_shape=nperseg, axis=1)[:, ::hop, :]
    n_frames = frames.shape[1]

    win_sum = max(float(np.sum(window)), _EPS)
    win_scaled = (window * (2.0 / win_sum)).astype(dtype)

    # Apply window and run multi-threaded pocketfft across all frames & channels
    windowed = frames * win_scaled[None, None, :]
    spec = sp_fft.rfft(windowed, n=int(n_fft), axis=-1, workers=-1)  # (C, T, F)

    i0, i1, freqs = _freq_slice_bounds(
        n_fft, sample_rate, f_min, f_max, margin_bins=margin_bins
    )
    # Fix DC / Nyquist factor if included in cropped slice
    if i0 == 0 and spec.shape[-1] > 0:
        spec[:, :, 0] *= dtype(0.5)
    if n_fft % 2 == 0 and i1 == (n_fft // 2 + 1) and spec.shape[-1] > 1:
        spec[:, :, -1] *= dtype(0.5)

    # Crop frequency axis and transpose to (C, F_crop, T)
    cropped = np.ascontiguousarray(spec[:, :, i0:i1].transpose(0, 2, 1))
    times = (np.arange(n_frames, dtype=np.float64) * hop) / float(sample_rate) + float(time_offset_s)
    return freqs, times, cropped


def _mag_to_db32(mag: NDArray[np.floating], floor_db: float = -140.0) -> NDArray[np.float32]:
    mag32 = np.asarray(mag, dtype=np.float32)
    np.maximum(mag32, _EPS32, out=mag32)
    db = np.float32(20.0) * np.log10(mag32)
    np.maximum(db, np.float32(floor_db), out=db)
    return db


def compute_local_snr(
    db_matrix: NDArray[np.floating],
    median_bins: int = 31,
) -> NDArray[np.float32]:
    """Subtract sliding-median broadband noise floor along frequency axis (axis 0).

    Uses ``sliding_window_view`` + ``np.partition`` (O(k) Introselect in C)
    instead of full sorting, which is significantly faster than
    ``scipy.ndimage.median_filter`` on 2D spectrogram arrays.
    """
    arr = np.asarray(db_matrix, dtype=np.float32)
    n_f = arr.shape[0]
    if n_f < 3:
        return np.zeros_like(arr, dtype=np.float32)

    k = max(5, int(median_bins))
    if k % 2 == 0:
        k += 1
    k = min(k, n_f if n_f % 2 == 1 else max(3, n_f - 1))
    half = k // 2

    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    # windows shape: (n_f, n_t, k)
    windows = sliding_window_view(padded, window_shape=k, axis=0)
    # Partition along last axis (k) to get exact median in O(k)
    noise_floor = np.partition(windows, half, axis=-1)[:, :, half]
    return (arr - noise_floor).astype(np.float32)


def compute_reassigned_magnitude_db(
    mono: NDArray[np.float64],
    sample_rate: float,
    window: NDArray[np.float64],
    n_fft: int,
    hop: int,
    time_offset_s: float = 0.0,
    floor_db: float = -140.0,
    *,
    f_min: float = 0.0,
    f_max: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Auger-Flandrin time-frequency reassigned spectrogram (sharp sinusoidal ridges)."""
    freqs, times, mats = _compute_reassigned_batched(
        mono[np.newaxis, :],
        sample_rate,
        window,
        n_fft,
        hop,
        time_offset_s=time_offset_s,
        floor_db=floor_db,
        f_min=f_min,
        f_max=f_max,
    )
    return freqs, times, mats[0]


def _compute_reassigned_batched(
    channels_2d: NDArray[np.float64],
    sample_rate: float,
    window: NDArray[np.float64],
    n_fft: int,
    hop: int,
    *,
    time_offset_s: float = 0.0,
    floor_db: float = -140.0,
    f_min: float = 0.0,
    f_max: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Vectorized batched reassignment using ``np.bincount`` on cropped bands."""
    nperseg = len(window)
    t_axis = np.arange(nperseg, dtype=np.float64) - 0.5 * (nperseg - 1)
    t_win = t_axis * window
    d_win = np.gradient(window)

    # Crop to [f_min, f_max] with 4-bin guard margin before computing shifts
    freqs, times, s_h = _stft_batched(
        channels_2d, sample_rate, window, n_fft, hop,
        time_offset_s=time_offset_s, f_min=f_min, f_max=f_max, margin_bins=0, use_float32=True,
    )
    _, _, s_th = _stft_batched(
        channels_2d, sample_rate, t_win, n_fft, hop,
        time_offset_s=time_offset_s, f_min=f_min, f_max=f_max, margin_bins=0, use_float32=True,
    )
    _, _, s_dh = _stft_batched(
        channels_2d, sample_rate, d_win, n_fft, hop,
        time_offset_s=time_offset_s, f_min=f_min, f_max=f_max, margin_bins=0, use_float32=True,
    )

    c_count, n_f, n_t = s_h.shape
    scale_f = np.float32(-float(n_fft) / (2.0 * np.pi))
    scale_t = np.float32(1.0 / max(1.0, float(hop)))
    f_base = np.arange(n_f, dtype=np.float32)[:, None]
    t_base = np.arange(n_t, dtype=np.float32)[None, :]

    out = np.empty((c_count, n_f, n_t), dtype=np.float32)
    total_cells = n_f * n_t

    for c in range(c_count):
        sh_c = s_h[c]
        mag2 = (sh_c.real * sh_c.real + sh_c.imag * sh_c.imag).astype(np.float64)
        valid = mag2 > 1e-18

        if not np.any(valid):
            out[c].fill(np.float32(floor_db))
            continue

        # Compute shift only on valid bins to avoid NaN/div-by-zero
        inv_sh = np.conj(sh_c[valid]) / np.maximum(mag2[valid].astype(np.float32), np.float32(1e-30))
        ratio_f = s_dh[c][valid] * inv_sh
        ratio_t = s_th[c][valid] * inv_sh

        df_bins = np.clip(ratio_f.imag * scale_f, -4.0, 4.0)
        dt_frames = np.clip(ratio_t.real * scale_t, -2.0, 2.0)

        vf, vt = np.nonzero(valid)
        f_bin = np.rint(vf.astype(np.float32) + df_bins).astype(np.int64)
        t_bin = np.rint(vt.astype(np.float32) + dt_frames).astype(np.int64)

        in_bounds = (f_bin >= 0) & (f_bin < n_f) & (t_bin >= 0) & (t_bin < n_t)
        if np.any(in_bounds):
            flat_idx = f_bin[in_bounds] * n_t + t_bin[in_bounds]
            accum = np.bincount(flat_idx, weights=mag2[valid][in_bounds], minlength=total_cells)
            mag = np.sqrt(np.maximum(accum.reshape(n_f, n_t), 0.0))
            out[c] = _mag_to_db32(mag, floor_db=floor_db)
        else:
            out[c].fill(np.float32(floor_db))

    return freqs, times, out


def compute_interaural_coherence(
    audio: NDArray[np.float64],
    sample_rate: float,
    window: NDArray[np.float64],
    n_fft: int,
    hop: int,
    smooth_frames: int = 7,
    time_offset_s: float = 0.0,
    *,
    f_min: float = 0.0,
    f_max: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Compute time-frequency Magnitude-Squared Coherence between Left and Right."""
    freqs, times, stereo_z = _stft_batched(
        audio, sample_rate, window, n_fft, hop,
        time_offset_s=time_offset_s, f_min=f_min, f_max=f_max, use_float32=True,
    )
    s_l = stereo_z[0]
    s_r = stereo_z[1]

    k = max(3, int(smooth_frames))
    if k % 2 == 0:
        k += 1

    p_ll = s_l.real * s_l.real + s_l.imag * s_l.imag
    p_rr = s_r.real * s_r.real + s_r.imag * s_r.imag
    cross = s_l * np.conj(s_r)

    s_ll = ndimage.uniform_filter1d(p_ll, size=k, axis=1, mode="nearest")
    s_rr = ndimage.uniform_filter1d(p_rr, size=k, axis=1, mode="nearest")
    s_lr_re = ndimage.uniform_filter1d(cross.real, size=k, axis=1, mode="nearest")
    s_lr_im = ndimage.uniform_filter1d(cross.imag, size=k, axis=1, mode="nearest")

    num = s_lr_re * s_lr_re + s_lr_im * s_lr_im
    den = np.maximum(s_ll * s_rr, np.float32(1e-24))
    msc = np.clip(num / den, 0.0, 1.0).astype(np.float32)
    return freqs, times, msc


def _compute_zoom_czt_batched(
    channels_2d: NDArray[np.float64],
    sample_rate: float,
    window: NDArray[np.float64],
    hop: int,
    f_min_hz: float,
    f_max_hz: float,
    num_bins: int = 512,
    time_offset_s: float = 0.0,
    floor_db: float = -140.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Batched multi-threaded Bluestein CZT over ``[f_min_hz, f_max_hz]``."""
    fs = float(sample_rate)
    nyq = 0.5 * fs
    f0 = max(0.0, min(nyq - 1.0, float(f_min_hz)))
    f1 = max(f0 + 0.5, min(nyq, float(f_max_hz)))
    m = max(32, int(num_bins))
    nperseg = len(window)
    hop = max(1, int(hop))

    c_count, n_samples = channels_2d.shape
    if n_samples < nperseg:
        padded = np.zeros((c_count, nperseg), dtype=np.float64)
        padded[:, :n_samples] = channels_2d
        sig_in = padded
    else:
        sig_in = channels_2d

    n_frames = 1 + max(0, (sig_in.shape[1] - nperseg) // hop)
    stride_frames = int(np.ceil(n_frames / 600.0)) if n_frames > 600 else 1
    eff_hop = hop * stride_frames

    # Zero-copy strided frames: (C, n_sel_frames, nperseg)
    frames = sliding_window_view(sig_in, window_shape=nperseg, axis=1)[:, ::eff_hop, :]
    n_sel_frames = frames.shape[1]

    # Bluestein FFT-based CZT (batched & multi-threaded via scipy.fft)
    n_conv = sp_fft.next_fast_len(nperseg + m - 1)
    n_idx = np.arange(nperseg, dtype=np.float64)
    k_idx = np.arange(m, dtype=np.float64)
    d_omega = 2.0 * np.pi * (f1 - f0) / (max(1, m - 1) * fs)
    omega0 = 2.0 * np.pi * f0 / fs

    # Pre-chirp combined with window: win[n] * exp(-j*omega0*n) * exp(-j*d_omega*n^2/2)
    a_chirp = window * np.exp(-1j * (omega0 * n_idx + 0.5 * d_omega * (n_idx * n_idx)))
    # Convolution kernel chirp: exp(+j*d_omega*k^2/2) wrapped for circular convolution
    v = np.zeros(n_conv, dtype=np.complex128)
    v[:m] = np.exp(0.5j * d_omega * (k_idx * k_idx))
    neg_n = np.arange(1, nperseg, dtype=np.float64)
    v[n_conv - nperseg + 1 :] = np.exp(0.5j * d_omega * (neg_n[::-1] * neg_n[::-1]))
    v_fft = sp_fft.fft(v)

    y = frames * a_chirp[None, None, :]
    y_fft = sp_fft.fft(y, n=n_conv, axis=-1, workers=-1)
    y_fft *= v_fft[None, None, :]
    conv = sp_fft.ifft(y_fft, axis=-1, workers=-1)[:, :, :m]

    win_sum = max(float(np.sum(window)), _EPS)
    # Magnitude is invariant to the post-chirp unit-modulus phase factor!
    mag = (2.0 / win_sum) * np.abs(conv).transpose(0, 2, 1)  # (C, m, n_sel_frames)
    freqs = np.linspace(f0, f1, m, dtype=np.float64)
    times = (np.arange(n_sel_frames, dtype=np.float64) * eff_hop + 0.5 * nperseg) / fs + float(time_offset_s)
    return freqs, times, _mag_to_db32(mag, floor_db=floor_db)


def compute_zoom_czt_db(
    mono: NDArray[np.float64],
    sample_rate: float,
    window: NDArray[np.float64],
    hop: int,
    f_min_hz: float,
    f_max_hz: float,
    num_bins: int = 512,
    time_offset_s: float = 0.0,
    floor_db: float = -140.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Chirp-Z Transform spectrogram over a narrow frequency band ``[f_min_hz, f_max_hz]``."""
    freqs, times, mats = _compute_zoom_czt_batched(
        mono[np.newaxis, :],
        sample_rate,
        window,
        hop,
        f_min_hz,
        f_max_hz,
        num_bins=num_bins,
        time_offset_s=time_offset_s,
        floor_db=floor_db,
    )
    return freqs, times, mats[0]


def compute_spectrogram(
    audio: NDArray[np.float64],
    sample_rate: float,
    config: AnalysisConfig,
    *,
    time_offset_s: float = 0.0,
) -> SpectrogramResult:
    """Compute a spectrogram according to ``config`` on ``(2, N)`` float64 audio."""
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_m = np.zeros((0, 0), dtype=np.float32)
        return SpectrogramResult(
            frequencies_hz=empty_f,
            times_s=empty_f,
            values=empty_m,
            right_values=None,
            mode=config.mode,
            channel=config.channel,
            unit="dBFS",
            suggested_vmin=-120.0,
            suggested_vmax=0.0,
        )

    nperseg = max(64, int(config.window_size))
    if audio.shape[1] < nperseg:
        nperseg = max(64, int(2 ** int(np.floor(np.log2(max(64, audio.shape[1]))))))

    n_fft = int(nperseg * max(1, int(config.zero_pad_factor)))
    overlap = float(np.clip(config.overlap, 0.0, 0.95))
    hop = max(1, int(round(nperseg * (1.0 - overlap))))
    window = _make_window(config.window_name, nperseg, config.kaiser_beta)

    mode = config.mode
    channel = config.channel
    f_min = config.freq_min_hz
    f_max = config.freq_max_hz if config.freq_max_hz > f_min else 0.5 * float(sample_rate)

    # --- Interaural Phase Difference (float64 stereo) ---
    if mode == MODE_IPD:
        freqs, times, stereo_z = _stft_batched(
            audio, sample_rate, window, n_fft, hop,
            time_offset_s=time_offset_s, f_min=f_min, f_max=f_max, use_float32=False,
        )
        ipd = np.angle(stereo_z[0] * np.conj(stereo_z[1])).astype(np.float32)
        return SpectrogramResult(
            frequencies_hz=freqs,
            times_s=times,
            values=ipd,
            right_values=None,
            mode=mode,
            channel="stereo",
            unit="rad",
            suggested_vmin=-np.pi,
            suggested_vmax=np.pi,
        )

    # --- Interaural Coherence (batched stereo) ---
    if mode == MODE_COHERENCE:
        freqs, times, msc = compute_interaural_coherence(
            audio,
            sample_rate,
            window,
            n_fft,
            hop,
            smooth_frames=config.coherence_smooth_frames,
            time_offset_s=time_offset_s,
            f_min=f_min,
            f_max=f_max,
        )
        return SpectrogramResult(
            frequencies_hz=freqs,
            times_s=times,
            values=msc,
            right_values=None,
            mode=mode,
            channel="stereo",
            unit="MSC",
            suggested_vmin=0.0,
            suggested_vmax=1.0,
        )

    # --- Phase Spectrogram (float64 single channel) ---
    if mode == MODE_PHASE:
        mono = _select_mono_channel(
            audio, CHANNEL_LEFT if channel == CHANNEL_LR_DUAL else channel
        )
        freqs, times, z = _stft_batched(
            mono[np.newaxis, :], sample_rate, window, n_fft, hop,
            time_offset_s=time_offset_s, f_min=f_min, f_max=f_max, use_float32=False,
        )
        phase = np.angle(z[0]).astype(np.float32)
        return SpectrogramResult(
            frequencies_hz=freqs,
            times_s=times,
            values=phase,
            right_values=None,
            mode=mode,
            channel=channel,
            unit="rad",
            suggested_vmin=-np.pi,
            suggested_vmax=np.pi,
        )

    # --- Magnitude-like modes (batched across L/R when lr_dual is selected) ---
    unit = "dB SNR" if mode == MODE_LOCAL_SNR else "dBFS"
    vmin = 0.0 if mode == MODE_LOCAL_SNR else -110.0
    vmax = 30.0 if mode == MODE_LOCAL_SNR else -10.0

    channels_in = audio if channel == CHANNEL_LR_DUAL else _select_mono_channel(audio, channel)[np.newaxis, :]

    if mode == MODE_REASSIGNED:
        freqs, times, mats = _compute_reassigned_batched(
            channels_in, sample_rate, window, n_fft, hop,
            time_offset_s=time_offset_s, floor_db=config.floor_db, f_min=f_min, f_max=f_max,
        )
    elif mode == MODE_ZOOM_CZT:
        freqs, times, mats = _compute_zoom_czt_batched(
            channels_in, sample_rate, window, hop, f_min, f_max,
            num_bins=config.czt_bins, time_offset_s=time_offset_s, floor_db=config.floor_db,
        )
    else:
        freqs, times, z = _stft_batched(
            channels_in, sample_rate, window, n_fft, hop,
            time_offset_s=time_offset_s, f_min=f_min, f_max=f_max, use_float32=True,
        )
        mats = _mag_to_db32(np.abs(z), floor_db=config.floor_db)
        if mode == MODE_LOCAL_SNR:
            for c in range(mats.shape[0]):
                mats[c] = compute_local_snr(mats[c], median_bins=config.snr_median_bins)

    return SpectrogramResult(
        frequencies_hz=freqs,
        times_s=times,
        values=mats[0],
        right_values=mats[1] if channel == CHANNEL_LR_DUAL and mats.shape[0] > 1 else None,
        mode=mode,
        channel=channel,
        unit=unit,
        suggested_vmin=vmin,
        suggested_vmax=vmax,
    )
