"""Background QThread workers for the High-Resolution Spectral Analyzer."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from src.audio.spectral_analyzer import (
    AnalysisConfig,
    AudioSource,
    BufferAudioSource,
    StepMarker,
    compute_spectrogram,
    compute_welch_spectrum_lr,
    detect_binaural_pairs,
)


class OverviewWorker(QThread):
    """Computes a downsampled stereo waveform envelope for the overview minimap."""

    overviewReady = pyqtSignal(int, object, object)
    errorOccurred = pyqtSignal(int, str)

    def __init__(self, job_id: int, source: AudioSource, num_bins: int = 1200, parent=None):
        super().__init__(parent)
        self._job_id = int(job_id)
        self._source = source
        self._num_bins = int(num_bins)

    def run(self):
        try:
            mins, maxs = self._source.compute_overview(self._num_bins)
            if not self.isInterruptionRequested():
                self.overviewReady.emit(self._job_id, mins, maxs)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.errorOccurred.emit(self._job_id, str(exc))


class SpectralComputeWorker(QThread):
    """Computes spectrogram, integrated Welch spectrum, and binaural peaks off-thread."""

    resultReady = pyqtSignal(int, object, object, object)
    errorOccurred = pyqtSignal(int, str)

    def __init__(
        self,
        job_id: int,
        source: AudioSource,
        start_s: float,
        end_s: float,
        config: AnalysisConfig,
        *,
        detect_peaks: bool = True,
        min_snr_db: float = 8.0,
        max_beat_hz: float = 45.0,
        cached_welch=None,
        parent=None,
    ):
        super().__init__(parent)
        self._job_id = int(job_id)
        self._source = source
        self._start_s = float(start_s)
        self._end_s = float(end_s)
        self._config = config
        self._detect_peaks = bool(detect_peaks)
        self._min_snr_db = float(min_snr_db)
        self._max_beat_hz = float(max_beat_hz)
        self._cached_welch = cached_welch

    def run(self):
        try:
            sr = self._source.sample_rate
            audio, start_frame = self._source.read_time_range(self._start_s, self._end_s)
            if self.isInterruptionRequested():
                return
            actual_start_s = float(start_frame) / float(sr) if sr > 0 else self._start_s
            spec = compute_spectrogram(
                audio, sr, self._config, time_offset_s=actual_start_s
            )
            if self.isInterruptionRequested():
                return

            if self._cached_welch is not None:
                welch = self._cached_welch
            else:
                welch = compute_welch_spectrum_lr(
                    audio,
                    sr,
                    window_size=self._config.window_size,
                    zero_pad_factor=self._config.zero_pad_factor,
                    overlap=self._config.overlap,
                    window_name=self._config.window_name,
                    kaiser_beta=self._config.kaiser_beta,
                    snr_median_bins=max(11, self._config.snr_median_bins),
                    floor_db=self._config.floor_db,
                )
            if self.isInterruptionRequested():
                return

            pairs = []
            if self._detect_peaks and welch.frequencies_hz.size > 0:
                f_lo = max(10.0, self._config.freq_min_hz)
                f_hi = (
                    self._config.freq_max_hz
                    if self._config.freq_max_hz > f_lo
                    else 0.5 * sr
                )
                pairs = detect_binaural_pairs(
                    welch,
                    f_min_hz=f_lo,
                    f_max_hz=f_hi,
                    min_snr_db=self._min_snr_db,
                    max_beat_hz=self._max_beat_hz,
                )

            if not self.isInterruptionRequested():
                self.resultReady.emit(self._job_id, spec, welch, pairs)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.errorOccurred.emit(self._job_id, str(exc))


class InternalRenderWorker(QThread):
    """Renders a step or full track from TrackEditorApp into a BufferAudioSource."""

    renderReady = pyqtSignal(object)
    errorOccurred = pyqtSignal(str)

    def __init__(
        self,
        track_data: Dict[str, Any],
        *,
        step_index: Optional[int] = None,
        max_duration_s: Optional[float] = None,
        label: str = "Internal Track",
        parent=None,
    ):
        super().__init__(parent)
        self._track_data = copy.deepcopy(track_data)
        self._step_index = step_index
        self._max_duration_s = max_duration_s
        self._label = label

    def run(self):
        try:
            from src.synth_functions import sound_creator

            gs = self._track_data.get("global_settings", {}) or {}
            sr = int(gs.get("sample_rate", 44100))
            steps = self._track_data.get("steps", []) or []
            if not steps:
                raise ValueError("Track has no steps to analyze.")

            if self._step_index is not None:
                if not (0 <= self._step_index < len(steps)):
                    raise IndexError("Selected step index is out of range.")
                step = copy.deepcopy(steps[self._step_index])
                if self._max_duration_s is not None and self._max_duration_s > 0:
                    step["duration"] = min(float(step.get("duration", 10.0)), float(self._max_duration_s))
                audio_f2 = sound_creator.generate_single_step_audio_segment(
                    step,
                    gs,
                    float(step.get("duration", 10.0)),
                )
                desc = str(step.get("description", "") or f"Step {self._step_index + 1}")
                dur = audio_f2.shape[0] / float(sr) if audio_f2.ndim == 2 else 0.0
                markers = [StepMarker(0.0, dur, f"Step {self._step_index + 1}: {desc}")]
                source = BufferAudioSource(
                    audio_f2,
                    float(sr),
                    label=f"Step {self._step_index + 1}: {desc}",
                    step_markers=markers,
                    channel_major=False,
                )
                if not self.isInterruptionRequested():
                    self.renderReady.emit(source)
                return

            # Full track assembly
            audio_f2 = sound_creator.assemble_track_from_data(self._track_data, sr)
            markers: List[StepMarker] = []
            t_cursor = 0.0
            cf = float(gs.get("crossfade_duration", 0.0) or 0.0)
            cf_ov = float(gs.get("crossfade_overlap", 1.0) or 1.0)
            for i, s in enumerate(steps):
                dur = float(s.get("duration", 0.0) or 0.0)
                desc = str(s.get("description", "") or f"Step {i + 1}")
                markers.append(StepMarker(t_cursor, t_cursor + dur, f"Step {i + 1}: {desc}"))
                adv = max(0.0, dur - cf * cf_ov) if cf > 0 else dur
                t_cursor += adv

            source = BufferAudioSource(
                audio_f2,
                float(sr),
                label=self._label,
                step_markers=markers,
                channel_major=False,
            )
            if not self.isInterruptionRequested():
                self.renderReady.emit(source)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.errorOccurred.emit(str(exc))
