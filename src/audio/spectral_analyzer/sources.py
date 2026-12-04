"""Unified streaming and in-memory audio sources for the spectral analyzer.

All sources expose a canonical channel-major ``(2, frames)`` float64 interface
anchored to absolute sample indices, supporting random-access windowed reads
for very long external WAV/FLAC files without loading the whole file into RAM.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
import soundfile as sf


@dataclass(frozen=True)
class StepMarker:
    """Optional step boundary annotation for internally rendered tracks."""

    start_s: float
    end_s: float
    label: str


class AudioSource(ABC):
    """Abstract stereo audio source with windowed random access."""

    @property
    @abstractmethod
    def sample_rate(self) -> float:
        """Sample rate in Hz."""

    @property
    @abstractmethod
    def total_frames(self) -> int:
        """Total number of audio frames."""

    @property
    def duration_seconds(self) -> float:
        sr = self.sample_rate
        return float(self.total_frames) / float(sr) if sr > 0 else 0.0

    @property
    @abstractmethod
    def label(self) -> str:
        """Human-readable source label."""

    @property
    def step_markers(self) -> Sequence[StepMarker]:
        return ()

    @abstractmethod
    def read_region(self, start_frame: int, num_frames: int) -> NDArray[np.float64]:
        """Read ``num_frames`` starting at ``start_frame`` as ``(2, N)`` float64."""

    def read_time_range(self, start_s: float, end_s: float) -> Tuple[NDArray[np.float64], int]:
        """Read ``[start_s, end_s]`` in seconds, returning ``(audio_2xN, start_frame)``."""
        sr = self.sample_rate
        s0 = max(0, min(self.total_frames, int(round(start_s * sr))))
        s1 = max(s0, min(self.total_frames, int(round(end_s * sr))))
        return self.read_region(s0, s1 - s0), s0

    def compute_overview(self, num_bins: int = 1200) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Compute downsampled ``(min_vals, max_vals)`` arrays of shape ``(2, bins)``."""
        bins = max(16, int(num_bins))
        total = self.total_frames
        if total <= 0:
            zeros = np.zeros((2, bins), dtype=np.float32)
            return zeros, zeros

        mins = np.full((2, bins), np.inf, dtype=np.float32)
        maxs = np.full((2, bins), -np.inf, dtype=np.float32)

        # Read in bounded chunks aligned to integer bin boundaries where possible
        frames_per_bin = total / float(bins)
        bin_edges = np.round(np.linspace(0, total, bins + 1)).astype(np.int64)
        max_chunk_frames = max(65536, min(total, 524288))

        b_start = 0
        while b_start < bins:
            f_start = int(bin_edges[b_start])
            # Advance b_end to fit within max_chunk_frames
            b_end = int(np.searchsorted(bin_edges, f_start + max_chunk_frames, side="right")) - 1
            b_end = max(b_start + 1, min(bins, b_end))
            f_end = int(bin_edges[b_end])
            count = f_end - f_start
            if count <= 0:
                b_start = b_end
                continue

            block = self.read_region(f_start, count).astype(np.float32, copy=False)
            n_read = block.shape[1]
            if n_read == 0:
                break

            n_bins_chunk = b_end - b_start
            # Fast vectorized path when every bin has uniform width >= 1
            if frames_per_bin >= 2.0 and n_read >= n_bins_chunk:
                step = n_read // n_bins_chunk
                usable = step * n_bins_chunk
                if step >= 1 and usable > 0:
                    reshaped = block[:, :usable].reshape(2, n_bins_chunk, step)
                    mins[:, b_start:b_end] = reshaped.min(axis=2)
                    maxs[:, b_start:b_end] = reshaped.max(axis=2)
                    # Fold any trailing remainder into the last bin of this chunk
                    if usable < n_read:
                        rem = block[:, usable:]
                        mins[:, b_end - 1] = np.minimum(mins[:, b_end - 1], rem.min(axis=1))
                        maxs[:, b_end - 1] = np.maximum(maxs[:, b_end - 1], rem.max(axis=1))
                    b_start = b_end
                    continue

            # Fallback for ultra-short signals (fewer samples than bins)
            local_edges = np.clip(bin_edges[b_start : b_end + 1] - f_start, 0, n_read)
            for idx in range(n_bins_chunk):
                f0 = int(local_edges[idx])
                f1 = max(f0 + 1, int(local_edges[idx + 1]))
                f1 = min(f1, n_read)
                if f0 < f1:
                    seg = block[:, f0:f1]
                    mins[:, b_start + idx] = seg.min(axis=1)
                    maxs[:, b_start + idx] = seg.max(axis=1)
            b_start = b_end

        # Replace any untouched infs with 0
        np.nan_to_num(mins, copy=False, posinf=0.0, neginf=0.0)
        np.nan_to_num(maxs, copy=False, posinf=0.0, neginf=0.0)
        return mins, maxs

    def close(self) -> None:
        """Release any underlying file handles."""


def _normalize_stereo(audio: NDArray[np.floating]) -> NDArray[np.float64]:
    """Convert 1D, (frames, 2), or (2, frames) audio into contiguous (2, frames) float64."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.vstack([arr, arr])
    if arr.ndim == 2:
        if arr.shape[0] == 2 and arr.shape[1] != 2:
            return np.ascontiguousarray(arr)
        if arr.shape[1] == 2:
            return np.ascontiguousarray(arr.T)
        if arr.shape[0] == 1:
            return np.vstack([arr[0], arr[0]])
        if arr.shape[1] == 1:
            col = arr[:, 0]
            return np.vstack([col, col])
        # Multi-channel: take first two channels
        if arr.shape[0] > arr.shape[1]:
            return np.ascontiguousarray(arr[:, :2].T)
        return np.ascontiguousarray(arr[:2, :])
    return np.zeros((2, 0), dtype=np.float64)


class BufferAudioSource(AudioSource):
    """In-memory stereo buffer source (for internal renders, previews, or decoded MP3s)."""

    def __init__(
        self,
        audio: NDArray[np.floating],
        sample_rate: float,
        label: str = "Internal Buffer",
        step_markers: Sequence[StepMarker] = (),
        channel_major: Optional[bool] = None,
        storage_dtype=np.float32,
    ) -> None:
        arr = np.asarray(audio, dtype=storage_dtype)
        if channel_major is True and arr.ndim == 2 and arr.shape[0] == 2:
            self._data = np.ascontiguousarray(arr)
        elif channel_major is False and arr.ndim == 2 and arr.shape[1] == 2:
            self._data = np.ascontiguousarray(arr.T)
        else:
            self._data = np.ascontiguousarray(_normalize_stereo(arr), dtype=storage_dtype)
        self._sample_rate = float(sample_rate)
        self._label = str(label)
        self._step_markers = tuple(step_markers)

    @property
    def sample_rate(self) -> float:
        return self._sample_rate

    @property
    def total_frames(self) -> int:
        return int(self._data.shape[1])

    @property
    def label(self) -> str:
        return self._label

    @property
    def step_markers(self) -> Sequence[StepMarker]:
        return self._step_markers

    def read_region(self, start_frame: int, num_frames: int) -> NDArray[np.float64]:
        if num_frames <= 0 or self.total_frames == 0:
            return np.zeros((2, 0), dtype=np.float64)
        s0 = max(0, min(self.total_frames, int(start_frame)))
        s1 = max(s0, min(self.total_frames, s0 + int(num_frames)))
        return np.ascontiguousarray(self._data[:, s0:s1], dtype=np.float64)


# Formats where libsndfile random-access seeking can corrupt compressed bit-reservoir frames
_SEQUENTIAL_DECODE_EXTS = {".mp3", ".m4a", ".aac", ".opus", ".wma"}


class FileAudioSource(AudioSource):
    """Random-access streaming source for WAV/FLAC, sequential decode for MP3/compressed."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._sf: Optional[sf.SoundFile] = None
        self._fallback_buffer: Optional[BufferAudioSource] = None
        self._label = self._path.name

        ext = self._path.suffix.lower()
        use_sequential = ext in _SEQUENTIAL_DECODE_EXTS

        if not use_sequential:
            try:
                handle = sf.SoundFile(str(self._path), mode="r")
                if str(getattr(handle, "format", "")).upper() == "MP3":
                    handle.close()
                    use_sequential = True
                else:
                    self._sf = handle
                    self._sample_rate = float(handle.samplerate)
                    self._total_frames = int(handle.frames)
                    self._channels = int(handle.channels)
            except Exception:
                use_sequential = True

        if use_sequential:
            self._decode_sequentially()

    def _decode_sequentially(self) -> None:
        """Decode MP3/compressed files sequentially without seeking to avoid libmpg123 errors."""
        # Prefer librosa/audioread (or ffmpeg/pyav if installed) first for MP3 resilience,
        # falling back to sequential soundfile.read (no seek) if needed.
        data = None
        sr = None
        try:
            import librosa

            y, sr_val = librosa.load(str(self._path), sr=None, mono=False, dtype=np.float32)
            data = y
            sr = float(sr_val)
        except Exception:
            pass

        if data is None:
            raw, sr_val = sf.read(str(self._path), dtype="float32", always_2d=True)
            data = raw
            sr = float(sr_val)

        self._fallback_buffer = BufferAudioSource(
            data,
            sr,
            label=self._label,
            storage_dtype=np.float32,
        )
        self._sample_rate = self._fallback_buffer.sample_rate
        self._total_frames = self._fallback_buffer.total_frames
        self._channels = 2

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sample_rate(self) -> float:
        return self._sample_rate

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def label(self) -> str:
        return self._label

    def read_region(self, start_frame: int, num_frames: int) -> NDArray[np.float64]:
        if self._fallback_buffer is not None:
            return self._fallback_buffer.read_region(start_frame, num_frames)
        if num_frames <= 0 or self._total_frames == 0:
            return np.zeros((2, 0), dtype=np.float64)
        s0 = max(0, min(self._total_frames, int(start_frame)))
        count = max(0, min(self._total_frames - s0, int(num_frames)))
        if count <= 0:
            return np.zeros((2, 0), dtype=np.float64)
        with self._lock:
            if self._sf is None:
                return np.zeros((2, 0), dtype=np.float64)
            self._sf.seek(s0)
            data = self._sf.read(frames=count, dtype="float64", always_2d=True)
        if data.shape[1] == 1:
            col = data[:, 0]
            return np.vstack([col, col])
        return np.ascontiguousarray(data[:, :2].T)

    def close(self) -> None:
        with self._lock:
            if self._sf is not None:
                try:
                    self._sf.close()
                except Exception:
                    pass
                self._sf = None
