"""Non-modal High-Resolution Spectral Analyzer dialog (Sonic Visualiser-inspired).

Supports external audio files (with streaming windowed reads and selectable
time ranges) and internally rendered BinauralBuilder steps/tracks, offering
adjustable FFT/zero-pad/overlap resolution, Reassigned, Local SNR, Phase/IPD,
Interaural Coherence, and Zoom-CZT modes with real-time QImage rendering.
"""

from __future__ import annotations

import csv
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from PyQt5.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

try:
    from PyQt5.QtMultimedia import QAudio, QAudioDeviceInfo, QAudioFormat, QAudioOutput

    QT_MULTIMEDIA_AVAILABLE = True
except Exception:
    QT_MULTIMEDIA_AVAILABLE = False

from src.audio.spectral_analyzer import (
    ALL_MODES,
    CHANNEL_LABELS,
    CHANNEL_LEFT,
    CHANNEL_LR_DUAL,
    COLORMAP_NAMES,
    MODE_COHERENCE,
    MODE_IPD,
    MODE_LABELS,
    MODE_LOCAL_SNR,
    MODE_PHASE,
    MODE_REASSIGNED,
    MODE_STFT,
    MODE_ZOOM_CZT,
    OVERLAP_OPTIONS,
    WINDOW_OPTIONS,
    WINDOW_SIZES,
    ZERO_PAD_FACTORS,
    AnalysisConfig,
    AudioSource,
    BinauralPeakPair,
    BufferAudioSource,
    FileAudioSource,
    SpectrogramResult,
    SpectrumSlice,
    StepMarker,
    map_dual_lr_to_rgba,
    map_matrix_to_rgba,
)
from .collapsible_box import CollapsibleBox
from .spectral_analyzer_worker import (
    InternalRenderWorker,
    OverviewWorker,
    SpectralComputeWorker,
)


def _format_time_s(seconds: float) -> str:
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


class WaveformOverviewWidget(QWidget):
    """Full-track stereo waveform minimap with drag-to-select time range."""

    rangeSelected = pyqtSignal(float, float)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._mins: Optional[NDArray[np.float32]] = None
        self._maxs: Optional[NDArray[np.float32]] = None
        self._duration_s: float = 0.0
        self._sel_start_s: float = 0.0
        self._sel_end_s: float = 0.0
        self._playhead_s: Optional[float] = None
        self._markers: Tuple[StepMarker, ...] = ()
        self._dragging: bool = False
        self._drag_anchor_s: float = 0.0
        self.setMinimumHeight(56)
        self.setMaximumHeight(74)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.SplitHCursor)
        self.setToolTip("Click and drag to select a time range to analyze")

    def set_overview(
        self,
        mins: Optional[NDArray[np.float32]],
        maxs: Optional[NDArray[np.float32]],
        duration_s: float,
        markers: Sequence[StepMarker] = (),
    ) -> None:
        self._mins = mins
        self._maxs = maxs
        self._duration_s = max(0.0, float(duration_s))
        self._markers = tuple(markers)
        self.update()

    def set_selection(self, start_s: float, end_s: float) -> None:
        self._sel_start_s = max(0.0, float(start_s))
        self._sel_end_s = max(self._sel_start_s, float(end_s))
        self.update()

    def set_playhead(self, time_s: Optional[float]) -> None:
        self._playhead_s = time_s
        self.update()

    def set_preview_viewport(self, t0: float, t1: float, f0: float, f1: float) -> None:
        """Instantly preview a pan/zoom transform on the cached QImage while FFT recomputes."""
        self._preview_viewport = (float(t0), float(t1), float(f0), float(f1))
        self.update()

    def _x_to_time(self, x: float) -> float:
        w = max(1.0, float(self.width()))
        frac = min(1.0, max(0.0, x / w))
        return frac * self._duration_s

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._duration_s > 0:
            self._dragging = True
            self._drag_anchor_s = self._x_to_time(float(event.pos().x()))
            self._sel_start_s = self._drag_anchor_s
            self._sel_end_s = self._drag_anchor_s
            self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and self._duration_s > 0:
            cur = self._x_to_time(float(event.pos().x()))
            self._sel_start_s = min(self._drag_anchor_s, cur)
            self._sel_end_s = max(self._drag_anchor_s, cur)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.LeftButton:
            self._dragging = False
            cur = self._x_to_time(float(event.pos().x()))
            s0 = min(self._drag_anchor_s, cur)
            s1 = max(self._drag_anchor_s, cur)
            # If user just clicked (tiny drag), center a window around click
            if s1 - s0 < max(0.05, self._duration_s * 0.002):
                half = min(15.0, self._duration_s * 0.25)
                s0 = max(0.0, cur - half)
                s1 = min(self._duration_s, cur + half)
                if s1 - s0 < 0.1:
                    s0, s1 = 0.0, self._duration_s
            self._sel_start_s = s0
            self._sel_end_s = s1
            self.update()
            self.rangeSelected.emit(s0, s1)
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())
        painter.fillRect(QRectF(0, 0, w, h), QColor("#0E1013"))

        if self._duration_s <= 0 or self._mins is None or self._maxs is None:
            painter.setPen(QColor("#6E7681"))
            painter.setFont(QFont("Segoe UI", 8))
            painter.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignCenter,
                "Overview Minimap — Load an external file or render a step/track to select a time range",
            )
            painter.setPen(QPen(QColor("#2A3038"), 1.0))
            painter.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))
            return

        bins = self._mins.shape[1]
        if bins > 0:
            mid_l = h * 0.27
            mid_r = h * 0.73
            amp_h = h * 0.22
            xs = np.linspace(0.0, w, bins)

            painter.setPen(QPen(QColor(45, 212, 191, 165), 1.0))
            for i in range(bins):
                y0 = mid_l - float(self._maxs[0, i]) * amp_h
                y1 = mid_l - float(self._mins[0, i]) * amp_h
                painter.drawLine(QPointF(xs[i], y0), QPointF(xs[i], y1))

            painter.setPen(QPen(QColor(245, 158, 11, 150), 1.0))
            for i in range(bins):
                y0 = mid_r - float(self._maxs[1, i]) * amp_h
                y1 = mid_r - float(self._mins[1, i]) * amp_h
                painter.drawLine(QPointF(xs[i], y0), QPointF(xs[i], y1))

        # Step markers
        if self._markers:
            painter.setPen(QPen(QColor(255, 255, 255, 55), 1.0, Qt.DashLine))
            for mk in self._markers:
                if mk.start_s > 0:
                    mx = (mk.start_s / self._duration_s) * w
                    painter.drawLine(QPointF(mx, 0.0), QPointF(mx, h))

        # Selected time-range highlight
        x0 = (self._sel_start_s / self._duration_s) * w
        x1 = (self._sel_end_s / self._duration_s) * w
        if x1 > x0:
            # Dim non-selected regions
            painter.fillRect(QRectF(0.0, 0.0, x0, h), QColor(0, 0, 0, 120))
            painter.fillRect(QRectF(x1, 0.0, w - x1, h), QColor(0, 0, 0, 120))
            # Highlight selected window border
            painter.fillRect(QRectF(x0, 0.0, x1 - x0, h), QColor(45, 212, 191, 24))
            painter.setPen(QPen(QColor("#2DD4BF"), 1.5))
            painter.drawRect(QRectF(x0, 0.5, max(1.0, x1 - x0), h - 1.0))

        # Playhead
        if self._playhead_s is not None and 0.0 <= self._playhead_s <= self._duration_s:
            px = (self._playhead_s / self._duration_s) * w
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.drawLine(QPointF(px, 0.0), QPointF(px, h))

        painter.setPen(QPen(QColor("#2A3038"), 1.0))
        painter.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))


class SpectrogramCanvas(QWidget):
    """High-speed QImage/QPainter spectrogram viewer with pan, zoom, box-zoom & caliper."""

    TOOL_PAN = "pan"
    TOOL_BOX_ZOOM = "box_zoom"
    TOOL_CALIPER = "caliper"

    freqRangeRequested = pyqtSignal(float, float)
    timeRangeRequested = pyqtSignal(float, float)
    viewportRangeRequested = pyqtSignal(float, float, float, float)
    resetViewRequested = pyqtSignal()
    cursorMoved = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._result: Optional[SpectrogramResult] = None
        self._qimage: Optional[QImage] = None
        self._rgba_buf: Optional[NDArray[np.uint8]] = None  # Keep reference alive for QImage
        self._colormap: str = "Studio Cyan"
        self._vmin: float = -110.0
        self._vmax: float = -10.0
        self._gamma: float = 1.0
        self._log_freq: bool = False
        self._peaks: List[BinauralPeakPair] = []
        self._show_peaks: bool = True
        self._playhead_s: Optional[float] = None
        self._tool_mode: str = self.TOOL_PAN

        self._hover_pos: Optional[QPointF] = None
        self._box_start: Optional[QPointF] = None
        self._box_end: Optional[QPointF] = None
        self._caliper_start: Optional[QPointF] = None
        self._caliper_end: Optional[QPointF] = None

        # Panning & instant visual viewport preview state
        self._pan_active: bool = False
        self._pan_axis: str = "both"  # "both", "time", "freq"
        self._pan_start_pos: Optional[QPointF] = None
        self._pan_offset: QPointF = QPointF(0.0, 0.0)
        self._right_press_pos: Optional[QPointF] = None
        self._preview_viewport: Optional[Tuple[float, float, float, float]] = None

        self._pad_left = 62.0
        self._pad_right = 14.0
        self._pad_top = 12.0
        self._pad_bottom = 28.0

        self.setMinimumHeight(260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._update_cursor()

    @property
    def tool_mode(self) -> str:
        return self._tool_mode

    def set_tool_mode(self, mode: str) -> None:
        if mode in (self.TOOL_PAN, self.TOOL_BOX_ZOOM, self.TOOL_CALIPER):
            self._tool_mode = mode
            self._update_cursor()

    def _update_cursor(self) -> None:
        if self._pan_active:
            self.setCursor(Qt.ClosedHandCursor)
        elif self._tool_mode == self.TOOL_PAN:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.CrossCursor)

    def _plot_rect(self) -> QRectF:
        w = max(20.0, float(self.width()) - self._pad_left - self._pad_right)
        h = max(20.0, float(self.height()) - self._pad_top - self._pad_bottom)
        return QRectF(self._pad_left, self._pad_top, w, h)

    def set_result(
        self,
        result: Optional[SpectrogramResult],
        *,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        colormap: Optional[str] = None,
        gamma: Optional[float] = None,
        log_freq: Optional[bool] = None,
    ) -> None:
        self._result = result
        self._preview_viewport = None
        if vmin is not None:
            self._vmin = float(vmin)
        if vmax is not None:
            self._vmax = float(vmax)
        if colormap is not None:
            self._colormap = str(colormap)
        if gamma is not None:
            self._gamma = float(gamma)
        if log_freq is not None:
            self._log_freq = bool(log_freq)
        self._rebuild_image()
        self.update()

    def set_display_params(
        self,
        vmin: float,
        vmax: float,
        colormap: str,
        gamma: float,
        log_freq: bool,
    ) -> None:
        self._vmin = float(vmin)
        self._vmax = float(vmax)
        self._colormap = str(colormap)
        self._gamma = float(gamma)
        self._log_freq = bool(log_freq)
        self._rebuild_image()
        self.update()

    def set_peaks(self, peaks: Sequence[BinauralPeakPair], show: bool = True) -> None:
        self._peaks = list(peaks)
        self._show_peaks = bool(show)
        self.update()

    def set_show_peaks(self, show: bool) -> None:
        self._show_peaks = bool(show)
        self.update()

    def set_playhead(self, time_s: Optional[float]) -> None:
        self._playhead_s = time_s
        self.update()

    def set_preview_viewport(self, t0: float, t1: float, f0: float, f1: float) -> None:
        """Instantly preview a pan/zoom transform on the cached QImage while FFT recomputes."""
        self._preview_viewport = (float(t0), float(t1), float(f0), float(f1))
        self.update()

    def _resample_log_freq(self, mat: NDArray[np.float32], freqs: NDArray[np.float64]) -> NDArray[np.float32]:
        if freqs.size < 4 or mat.shape[0] < 4:
            return mat
        f_lo = max(1.0, float(freqs[0]))
        f_hi = max(f_lo + 1.0, float(freqs[-1]))
        n_out = min(1024, max(256, freqs.size))
        log_grid = np.geomspace(f_lo, f_hi, n_out)
        bin_idx = np.interp(log_grid, freqs, np.arange(freqs.size, dtype=np.float64))
        i0 = np.clip(np.floor(bin_idx).astype(np.int64), 0, freqs.size - 1)
        i1 = np.clip(i0 + 1, 0, freqs.size - 1)
        frac = (bin_idx - i0).astype(np.float32)[:, None]
        return mat[i0, :] * (1.0 - frac) + mat[i1, :] * frac

    def _rebuild_image(self) -> None:
        res = self._result
        if res is None or res.values.size == 0 or res.values.ndim != 2:
            self._qimage = None
            self._rgba_buf = None
            return

        vals = res.values
        rvals = res.right_values
        if self._log_freq and res.frequencies_hz.size >= 4:
            vals = self._resample_log_freq(vals, res.frequencies_hz)
            if rvals is not None:
                rvals = self._resample_log_freq(rvals, res.frequencies_hz)

        if rvals is not None:
            rgba = map_dual_lr_to_rgba(vals, rvals, self._vmin, self._vmax, gamma=self._gamma)
        else:
            cmap = (
                "Phase Cyclic"
                if res.mode in (MODE_PHASE, MODE_IPD) and self._colormap == "Studio Cyan"
                else self._colormap
            )
            rgba = map_matrix_to_rgba(vals, self._vmin, self._vmax, colormap_name=cmap, gamma=self._gamma)

        self._rgba_buf = rgba
        h, w, _ = rgba.shape
        self._qimage = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888)

    def _pos_to_tf(self, pos: QPointF) -> Optional[Tuple[float, float]]:
        res = self._result
        if res is None or res.frequencies_hz.size == 0 or res.times_s.size == 0:
            return None
        pr = self._plot_rect()
        if pr.width() <= 0 or pr.height() <= 0:
            return None
        tx = min(1.0, max(0.0, (pos.x() - pr.left()) / pr.width()))
        ty = min(1.0, max(0.0, (pr.bottom() - pos.y()) / pr.height()))
        t0, t1 = float(res.times_s[0]), float(res.times_s[-1])
        t_val = t0 + tx * max(1e-9, t1 - t0)
        f0, f1 = float(res.frequencies_hz[0]), float(res.frequencies_hz[-1])
        if self._log_freq:
            lf0 = math.log10(max(1.0, f0))
            lf1 = math.log10(max(max(1.0, f0) + 1.0, f1))
            f_val = 10.0 ** (lf0 + ty * (lf1 - lf0))
        else:
            f_val = f0 + ty * max(1e-9, f1 - f0)
        return t_val, f_val

    def _freq_to_y(self, freq_hz: float, pr: QRectF) -> float:
        res = self._result
        if res is None or res.frequencies_hz.size == 0:
            return pr.bottom()
        f0, f1 = float(res.frequencies_hz[0]), float(res.frequencies_hz[-1])
        if self._log_freq:
            lf0 = math.log10(max(1.0, f0))
            lf1 = math.log10(max(max(1.0, f0) + 1.0, f1))
            norm = (math.log10(max(1.0, freq_hz)) - lf0) / max(1e-9, lf1 - lf0)
        else:
            norm = (freq_hz - f0) / max(1e-9, f1 - f0)
        return pr.bottom() - norm * pr.height()

    def wheelEvent(self, event):
        res = self._result
        if res is None or res.frequencies_hz.size < 2 or res.times_s.size < 2:
            return
        tf = self._pos_to_tf(QPointF(event.pos()))
        if tf is None:
            return
        t_cur, f_cur = tf
        delta = event.angleDelta().y()
        if delta == 0:
            return
        zoom = 0.78 if delta > 0 else 1.28
        mods = event.modifiers()

        if mods & Qt.ShiftModifier:
            # Shift + Wheel pans horizontally along Time
            t0, t1 = float(res.times_s[0]), float(res.times_s[-1])
            span = max(0.1, t1 - t0)
            shift = (-0.18 if delta > 0 else 0.18) * span
            nt0 = max(0.0, t0 + shift)
            self.timeRangeRequested.emit(nt0, nt0 + span)
        elif mods & Qt.ControlModifier:
            # Ctrl + Wheel zooms Time around cursor
            t0, t1 = float(res.times_s[0]), float(res.times_s[-1])
            new_span = max(0.25, (t1 - t0) * zoom)
            ratio = (t_cur - t0) / max(1e-9, t1 - t0)
            nt0 = max(0.0, t_cur - ratio * new_span)
            nt1 = nt0 + new_span
            self.timeRangeRequested.emit(nt0, nt1)
        else:
            # Plain Wheel zooms Frequency around cursor
            f0, f1 = float(res.frequencies_hz[0]), float(res.frequencies_hz[-1])
            new_span = max(2.0, (f1 - f0) * zoom)
            ratio = (f_cur - f0) / max(1e-9, f1 - f0)
            nf0 = max(0.0, f_cur - ratio * new_span)
            nf1 = nf0 + new_span
            self.freqRangeRequested.emit(nf0, nf1)
        event.accept()

    def _begin_pan(self, pos: QPointF, axis: str = "both") -> None:
        self._pan_active = True
        self._pan_axis = axis
        self._pan_start_pos = pos
        self._pan_offset = QPointF(0.0, 0.0)
        self._update_cursor()

    def _commit_pan(self) -> None:
        res = self._result
        dx = float(self._pan_offset.x())
        dy = float(self._pan_offset.y())
        axis = self._pan_axis
        self._pan_active = False
        self._pan_start_pos = None
        self._pan_offset = QPointF(0.0, 0.0)
        self._update_cursor()

        if res is None or res.frequencies_hz.size < 2 or res.times_s.size < 2:
            self.update()
            return
        if abs(dx) < 2.0 and abs(dy) < 2.0:
            self.update()
            return

        pr = self._plot_rect()
        t0, t1 = float(res.times_s[0]), float(res.times_s[-1])
        f0, f1 = float(res.frequencies_hz[0]), float(res.frequencies_hz[-1])
        t_span = max(0.1, t1 - t0)
        f_span = max(1.0, f1 - f0)

        nt0, nt1 = t0, t1
        nf0, nf1 = f0, f1

        if axis in ("both", "time") and abs(dx) >= 2.0 and pr.width() > 0:
            dt = -(dx / pr.width()) * t_span
            nt0 = max(0.0, t0 + dt)
            nt1 = nt0 + t_span

        if axis in ("both", "freq") and abs(dy) >= 2.0 and pr.height() > 0:
            # Dragging downward (dy > 0) shifts viewport toward higher frequencies
            df = (dy / pr.height()) * f_span
            nf0 = max(0.0, f0 + df)
            nf1 = nf0 + f_span

        self.viewportRangeRequested.emit(nt0, nt1, nf0, nf1)
        self.update()

    def mousePressEvent(self, event):
        pos = QPointF(event.pos())
        pr = self._plot_rect()
        mods = event.modifiers()

        # Middle button always pans
        if event.button() == Qt.MiddleButton:
            self._begin_pan(pos, axis="both")
            self.update()
            return

        # Right button: drag to pan, or click (no drag) for context menu
        if event.button() == Qt.RightButton:
            self._right_press_pos = pos
            self._begin_pan(pos, axis="both")
            self.update()
            return

        if event.button() == Qt.LeftButton:
            # Dragging directly on the left frequency axis pans frequency only
            if pos.x() < pr.left() and pr.top() <= pos.y() <= pr.bottom():
                self._begin_pan(pos, axis="freq")
                self.update()
                return
            # Dragging directly on the bottom time axis pans time only
            if pos.y() > pr.bottom() and pr.left() <= pos.x() <= pr.right():
                self._begin_pan(pos, axis="time")
                self.update()
                return

            if pr.contains(pos):
                if (mods & Qt.AltModifier) or self._tool_mode == self.TOOL_CALIPER:
                    self._caliper_start = pos
                    self._caliper_end = pos
                elif (mods & Qt.ShiftModifier) or self._tool_mode == self.TOOL_BOX_ZOOM:
                    self._box_start = pos
                    self._box_end = pos
                else:
                    # Default Pan / Drag mode
                    self._caliper_start = None
                    self._caliper_end = None
                    self._begin_pan(pos, axis="both")
                self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = QPointF(event.pos())
        self._hover_pos = pos

        if self._pan_active and self._pan_start_pos is not None:
            dx = pos.x() - self._pan_start_pos.x()
            dy = pos.y() - self._pan_start_pos.y()
            if self._pan_axis == "time":
                dy = 0.0
            elif self._pan_axis == "freq":
                dx = 0.0
            self._pan_offset = QPointF(dx, dy)
            self.update()
            return

        if self._box_start is not None:
            self._box_end = pos
        if self._caliper_start is not None:
            self._caliper_end = pos

        tf = self._pos_to_tf(pos)
        if tf is not None and self._result is not None:
            t_val, f_val = tf
            res = self._result
            ti = int(np.clip(np.searchsorted(res.times_s, t_val), 0, max(0, res.times_s.size - 1)))
            fi = int(np.clip(np.searchsorted(res.frequencies_hz, f_val), 0, max(0, res.frequencies_hz.size - 1)))
            val = float(res.values[fi, ti])
            if res.right_values is not None:
                rval = float(res.right_values[fi, ti])
                val_txt = f"L: {val:+.1f} {res.unit}  |  R: {rval:+.1f} {res.unit}"
            else:
                val_txt = f"{val:+.2f} {res.unit}"
            msg = f"Time: {_format_time_s(t_val)}   •   Freq: {f_val:.2f} Hz   •   {val_txt}"
            if self._caliper_start is not None and self._caliper_end is not None:
                tf0 = self._pos_to_tf(self._caliper_start)
                tf1 = self._pos_to_tf(self._caliper_end)
                if tf0 and tf1:
                    msg += f"   •   Caliper Δf: {abs(tf1[1] - tf0[1]):.3f} Hz  |  Δt: {abs(tf1[0] - tf0[0]):.3f} s"
            self.cursorMoved.emit(msg)
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan_active:
            was_right_click = (
                event.button() == Qt.RightButton
                and self._right_press_pos is not None
                and (QPointF(event.pos()) - self._right_press_pos).manhattanLength() < 4.0
            )
            self._right_press_pos = None
            if was_right_click:
                self._pan_active = False
                self._pan_start_pos = None
                self._pan_offset = QPointF(0.0, 0.0)
                self._update_cursor()
                self._show_context_menu(event.globalPos())
                self.update()
                return
            self._commit_pan()
            return

        if self._box_start is not None and self._box_end is not None:
            tf0 = self._pos_to_tf(self._box_start)
            tf1 = self._pos_to_tf(self._box_end)
            self._box_start = None
            self._box_end = None
            if tf0 and tf1:
                f_lo, f_hi = sorted((tf0[1], tf1[1]))
                t_lo, t_hi = sorted((tf0[0], tf1[0]))
                if (f_hi - f_lo >= 1.0) and (t_hi - t_lo >= 0.1):
                    self.viewportRangeRequested.emit(t_lo, t_hi, f_lo, f_hi)
                elif f_hi - f_lo >= 1.0:
                    self.freqRangeRequested.emit(f_lo, f_hi)
                elif t_hi - t_lo >= 0.1:
                    self.timeRangeRequested.emit(t_lo, t_hi)
            self.update()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.resetViewRequested.emit()
        super().mouseDoubleClickEvent(event)

    def _show_context_menu(self, global_pos) -> None:
        menu = QMenu(self)
        act_pan = menu.addAction("Pan / Drag Tool", lambda: self.set_tool_mode(self.TOOL_PAN))
        act_pan.setCheckable(True)
        act_pan.setChecked(self._tool_mode == self.TOOL_PAN)
        act_box = menu.addAction("Box Zoom Tool", lambda: self.set_tool_mode(self.TOOL_BOX_ZOOM))
        act_box.setCheckable(True)
        act_box.setChecked(self._tool_mode == self.TOOL_BOX_ZOOM)
        act_cal = menu.addAction("Δf Caliper Tool", lambda: self.set_tool_mode(self.TOOL_CALIPER))
        act_cal.setCheckable(True)
        act_cal.setChecked(self._tool_mode == self.TOOL_CALIPER)
        menu.addSeparator()
        menu.addAction("Reset View", self.resetViewRequested.emit)
        menu.exec_(global_pos)

    def leaveEvent(self, event):
        self._hover_pos = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())
        pr = self._plot_rect()

        painter.fillRect(QRectF(0, 0, w, h), QColor("#121417"))
        painter.fillRect(pr, QColor("#0E1013"))

        res = self._result
        if self._qimage is not None and res is not None:
            painter.save()
            painter.setClipRect(pr)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            if self._pan_active:
                target_rect = pr.translated(self._pan_offset)
            elif (
                self._preview_viewport is not None
                and not self._log_freq
                and res.times_s.size >= 2
                and res.frequencies_hz.size >= 2
            ):
                # Map the cached image into the new preview (t0, t1, f0, f1) immediately
                pt0, pt1, pf0, pf1 = self._preview_viewport
                rt0, rt1 = float(res.times_s[0]), float(res.times_s[-1])
                rf0, rf1 = float(res.frequencies_hz[0]), float(res.frequencies_hz[-1])
                p_tspan = max(1e-6, pt1 - pt0)
                p_fspan = max(1e-6, pf1 - pf0)
                x_left = pr.left() + ((rt0 - pt0) / p_tspan) * pr.width()
                x_right = pr.left() + ((rt1 - pt0) / p_tspan) * pr.width()
                y_bottom = pr.bottom() - ((rf0 - pf0) / p_fspan) * pr.height()
                y_top = pr.bottom() - ((rf1 - pf0) / p_fspan) * pr.height()
                target_rect = QRectF(x_left, y_top, x_right - x_left, y_bottom - y_top)
            else:
                target_rect = pr
            painter.drawImage(target_rect, self._qimage)
            painter.restore()
        else:
            painter.setPen(QColor("#8B949E"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(
                pr,
                Qt.AlignCenter,
                "Load an external audio file or analyze a step/track to display the high-resolution spectrogram",
            )

        # Axes & Grid
        if res is not None and res.frequencies_hz.size >= 2 and res.times_s.size >= 2:
            axis_font = QFont("JetBrains Mono", 8)
            painter.setFont(axis_font)
            f0, f1 = float(res.frequencies_hz[0]), float(res.frequencies_hz[-1])
            t0, t1 = float(res.times_s[0]), float(res.times_s[-1])

            # Y ticks (Frequency)
            n_yticks = 6
            for i in range(n_yticks + 1):
                frac = i / float(n_yticks)
                if self._log_freq:
                    lf0 = math.log10(max(1.0, f0))
                    lf1 = math.log10(max(max(1.0, f0) + 1.0, f1))
                    fv = 10.0 ** (lf0 + frac * (lf1 - lf0))
                else:
                    fv = f0 + frac * (f1 - f0)
                yy = pr.bottom() - frac * pr.height()
                painter.setPen(QPen(QColor(255, 255, 255, 26), 1.0))
                painter.drawLine(QPointF(pr.left(), yy), QPointF(pr.right(), yy))
                painter.setPen(QColor("#9DA7B3"))
                lbl = f"{fv:.1f}" if (f1 - f0) < 40.0 else f"{fv:.0f}"
                painter.drawText(
                    QRectF(2.0, yy - 7.0, self._pad_left - 8.0, 14.0),
                    Qt.AlignRight | Qt.AlignVCenter,
                    f"{lbl} Hz",
                )

            # X ticks (Time)
            n_xticks = 6
            for i in range(n_xticks + 1):
                frac = i / float(n_xticks)
                tv = t0 + frac * (t1 - t0)
                xx = pr.left() + frac * pr.width()
                painter.setPen(QPen(QColor(255, 255, 255, 26), 1.0))
                painter.drawLine(QPointF(xx, pr.top()), QPointF(xx, pr.bottom()))
                painter.setPen(QColor("#9DA7B3"))
                painter.drawText(
                    QRectF(xx - 34.0, pr.bottom() + 4.0, 68.0, 18.0),
                    Qt.AlignCenter,
                    _format_time_s(tv),
                )

            # Detected binaural peak markers overlay
            if self._show_peaks and self._peaks:
                for p in self._peaks[:12]:
                    for freq, col in ((p.freq_left_hz, "#2DD4BF"), (p.freq_right_hz, "#F59E0B")):
                        if f0 <= freq <= f1:
                            yy = self._freq_to_y(freq, pr)
                            painter.setPen(QPen(QColor(col), 1.0, Qt.DotLine))
                            painter.drawLine(QPointF(pr.left(), yy), QPointF(pr.right(), yy))

            # Playhead
            if self._playhead_s is not None and t0 <= self._playhead_s <= t1:
                px = pr.left() + ((self._playhead_s - t0) / max(1e-9, t1 - t0)) * pr.width()
                painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
                painter.drawLine(QPointF(px, pr.top()), QPointF(px, pr.bottom()))

        # Box zoom rectangle
        if self._box_start is not None and self._box_end is not None:
            rect = QRectF(self._box_start, self._box_end).normalized()
            painter.fillRect(rect, QColor(45, 212, 191, 35))
            painter.setPen(QPen(QColor("#2DD4BF"), 1.5, Qt.DashLine))
            painter.drawRect(rect)

        # Delta caliper
        if self._caliper_start is not None and self._caliper_end is not None:
            painter.setPen(QPen(QColor("#F59E0B"), 1.5))
            painter.drawLine(self._caliper_start, self._caliper_end)
            painter.setPen(QPen(QColor(245, 158, 11, 140), 1.0, Qt.DashLine))
            painter.drawLine(QPointF(pr.left(), self._caliper_start.y()), QPointF(pr.right(), self._caliper_start.y()))
            painter.drawLine(QPointF(pr.left(), self._caliper_end.y()), QPointF(pr.right(), self._caliper_end.y()))

        # Hover crosshair
        if self._hover_pos is not None and pr.contains(self._hover_pos):
            painter.setPen(QPen(QColor(255, 255, 255, 90), 1.0, Qt.DashLine))
            painter.drawLine(QPointF(self._hover_pos.x(), pr.top()), QPointF(self._hover_pos.x(), pr.bottom()))
            painter.drawLine(QPointF(pr.left(), self._hover_pos.y()), QPointF(pr.right(), self._hover_pos.y()))

        painter.setPen(QPen(QColor("#2A3038"), 1.0))
        painter.drawRect(pr.adjusted(0.5, 0.5, -0.5, -0.5))


class SpectrumSliceCanvas(QWidget):
    """Integrated Left (Cyan) & Right (Amber) Welch spectrum slice plot.

    Features a hover-over peak investigation cursor, live 60fps drag-to-pan,
    Shift+Drag frequency box-zoom, wheel zoom, and double-click reset.
    """

    freqRangeRequested = pyqtSignal(float, float)
    resetFreqRequested = pyqtSignal()
    cursorMoved = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._slice: Optional[SpectrumSlice] = None
        self._f_min: float = 0.0
        self._f_max: float = 1000.0
        self._show_snr: bool = False
        self._hover_pos: Optional[QPointF] = None
        self._drag_active: bool = False
        self._drag_start_x: float = 0.0
        self._drag_orig_fmin: float = 0.0
        self._drag_orig_fmax: float = 1000.0
        self._box_start_x: Optional[float] = None
        self._box_end_x: Optional[float] = None
        self.setMinimumHeight(140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip(
            "Hover: inspect L/R & local peak  •  Drag: pan frequency  •  "
            "Wheel: zoom frequency  •  Shift+Drag: box zoom  •  Double-click: reset"
        )

    def _plot_rect(self) -> QRectF:
        return QRectF(52.0, 10.0, max(20.0, float(self.width()) - 64.0), max(20.0, float(self.height()) - 32.0))

    def _x_to_freq(self, x: float) -> float:
        pr = self._plot_rect()
        tx = min(1.0, max(0.0, (x - pr.left()) / max(1.0, pr.width())))
        return self._f_min + tx * max(1e-9, self._f_max - self._f_min)

    def wheelEvent(self, event):
        if self._slice is None or self._slice.frequencies_hz.size < 2:
            return
        pr = self._plot_rect()
        tx = min(1.0, max(0.0, (float(event.pos().x()) - pr.left()) / max(1.0, pr.width())))
        f_cur = self._f_min + tx * max(1.0, self._f_max - self._f_min)
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & Qt.ShiftModifier:
            span = max(2.0, self._f_max - self._f_min)
            shift = (-0.18 if delta > 0 else 0.18) * span
            nf0 = max(0.0, self._f_min + shift)
            self._f_min, self._f_max = nf0, nf0 + span
            self.update()
            self.freqRangeRequested.emit(nf0, nf0 + span)
        else:
            zoom = 0.78 if delta > 0 else 1.28
            new_span = max(2.0, (self._f_max - self._f_min) * zoom)
            nf0 = max(0.0, f_cur - tx * new_span)
            self._f_min, self._f_max = nf0, nf0 + new_span
            self.update()
            self.freqRangeRequested.emit(nf0, nf0 + new_span)
        event.accept()

    def mousePressEvent(self, event):
        pos = QPointF(event.pos())
        if event.button() == Qt.LeftButton and self._slice is not None and self._plot_rect().contains(pos):
            if event.modifiers() & Qt.ShiftModifier:
                self._box_start_x = pos.x()
                self._box_end_x = pos.x()
            else:
                self._drag_active = True
                self._drag_start_x = pos.x()
                self._drag_orig_fmin = self._f_min
                self._drag_orig_fmax = self._f_max
                self.setCursor(Qt.ClosedHandCursor)
            self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = QPointF(event.pos())
        self._hover_pos = pos
        if self._drag_active and self._slice is not None:
            pr = self._plot_rect()
            dx = pos.x() - self._drag_start_x
            span = max(2.0, self._drag_orig_fmax - self._drag_orig_fmin)
            nyq = float(self._slice.frequencies_hz[-1]) if self._slice.frequencies_hz.size else 22050.0
            df = -(dx / max(1.0, pr.width())) * span
            nf0 = max(0.0, min(max(0.0, nyq - span), self._drag_orig_fmin + df))
            self._f_min = nf0
            self._f_max = nf0 + span
            self.update()
            return
        if self._box_start_x is not None:
            self._box_end_x = pos.x()
            self.update()
            return

        # Emit live hover readout for peak investigation
        if self._slice is not None and self._slice.frequencies_hz.size >= 2 and self._plot_rect().contains(pos):
            f_hz = self._x_to_freq(pos.x())
            sl = self._slice
            idx = int(np.clip(np.searchsorted(sl.frequencies_hz, f_hz), 0, sl.frequencies_hz.size - 1))
            l_arr = sl.left_snr_db if self._show_snr else sl.left_db
            r_arr = sl.right_snr_db if self._show_snr else sl.right_db
            unit = "dB SNR" if self._show_snr else "dBFS"
            self.cursorMoved.emit(
                f"Welch Cursor: {float(sl.frequencies_hz[idx]):.2f} Hz  •  "
                f"L: {float(l_arr[idx]):+.1f} {unit}  |  R: {float(r_arr[idx]):+.1f} {unit}"
            )
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_active and event.button() == Qt.LeftButton:
            self._drag_active = False
            self.setCursor(Qt.CrossCursor)
            if abs(self._f_min - self._drag_orig_fmin) > 1e-3:
                self.freqRangeRequested.emit(self._f_min, self._f_max)
            self.update()
            return
        if self._box_start_x is not None and self._box_end_x is not None:
            f0 = self._x_to_freq(self._box_start_x)
            f1 = self._x_to_freq(self._box_end_x)
            self._box_start_x = None
            self._box_end_x = None
            lo, hi = sorted((f0, f1))
            if hi - lo >= 1.0:
                self._f_min, self._f_max = lo, hi
                self.freqRangeRequested.emit(lo, hi)
            self.update()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.resetFreqRequested.emit()
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event):
        self._hover_pos = None
        self.update()
        super().leaveEvent(event)

    def set_slice(
        self,
        spec_slice: Optional[SpectrumSlice],
        f_min_hz: float,
        f_max_hz: float,
        show_snr: bool = False,
    ) -> None:
        self._slice = spec_slice
        self._f_min = float(f_min_hz)
        self._f_max = float(f_max_hz)
        self._show_snr = bool(show_snr)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        pr = self._plot_rect()

        painter.fillRect(QRectF(0, 0, w, h), QColor("#15181C"))
        painter.fillRect(pr, QColor("#1B1F24"))

        sl = self._slice
        if sl is None or sl.frequencies_hz.size < 2:
            painter.setPen(QColor("#6E7681"))
            painter.setFont(QFont("Segoe UI", 8))
            painter.drawText(pr, Qt.AlignCenter, "Integrated L/R Welch Spectrum")
            painter.setPen(QPen(QColor("#2A3038"), 1.0))
            painter.drawRect(pr)
            return

        f_lo = max(0.0, self._f_min)
        f_hi = self._f_max if self._f_max > f_lo else float(sl.frequencies_hz[-1])
        i0 = int(np.searchsorted(sl.frequencies_hz, f_lo, side="left"))
        i1 = int(np.searchsorted(sl.frequencies_hz, f_hi, side="right"))
        if i1 - i0 < 2:
            return

        freqs = sl.frequencies_hz[i0:i1]
        l_vals = (sl.left_snr_db if self._show_snr else sl.left_db)[i0:i1]
        r_vals = (sl.right_snr_db if self._show_snr else sl.right_db)[i0:i1]

        y_lo = -5.0 if self._show_snr else float(max(-130.0, min(float(l_vals.min()), float(r_vals.min())) - 5.0))
        y_hi = (
            max(25.0, float(max(float(l_vals.max()), float(r_vals.max()))) + 5.0)
            if self._show_snr
            else max(-10.0, float(max(float(l_vals.max()), float(r_vals.max()))) + 5.0)
        )
        span_f = max(1e-9, f_hi - f_lo)
        span_y = max(1e-9, y_hi - y_lo)

        # Max-preserving downsampling when dense so narrow peaks NEVER vanish visually!
        max_pts = max(240, int(pr.width() * 2))
        if freqs.size > max_pts:
            step = freqs.size // max_pts
            n_chunks = freqs.size // step
            usable = n_chunks * step
            f_sub = freqs[:usable].reshape(n_chunks, step).mean(axis=1)
            l_sub = l_vals[:usable].reshape(n_chunks, step).max(axis=1)
            r_sub = r_vals[:usable].reshape(n_chunks, step).max(axis=1)
        else:
            f_sub, l_sub, r_sub = freqs, l_vals, r_vals

        def _val_to_y(v: float) -> float:
            yn = (v - y_lo) / span_y
            return pr.bottom() - min(1.0, max(0.0, yn)) * pr.height()

        def _freq_to_x(f: float) -> float:
            return pr.left() + ((f - f_lo) / span_f) * pr.width()

        def _make_path(vals: NDArray[np.float32]) -> QPainterPath:
            path = QPainterPath()
            for idx in range(f_sub.size):
                x = _freq_to_x(float(f_sub[idx]))
                y = _val_to_y(float(vals[idx]))
                if idx == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            return path

        # Grid & Y labels
        painter.setFont(QFont("JetBrains Mono", 7))
        for frac in (0.0, 0.5, 1.0):
            yy = pr.bottom() - frac * pr.height()
            yv = y_lo + frac * (y_hi - y_lo)
            painter.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
            painter.drawLine(QPointF(pr.left(), yy), QPointF(pr.right(), yy))
            painter.setPen(QColor("#8B949E"))
            painter.drawText(QRectF(2.0, yy - 7.0, 46.0, 14.0), Qt.AlignRight | Qt.AlignVCenter, f"{yv:.0f} dB")

        # L (Cyan) and R (Amber) paths
        painter.setPen(QPen(QColor("#2DD4BF"), 1.5))
        painter.drawPath(_make_path(l_sub))
        painter.setPen(QPen(QColor("#F59E0B"), 1.5))
        painter.drawPath(_make_path(r_sub))

        # Box-zoom selection overlay
        if self._box_start_x is not None and self._box_end_x is not None:
            bx0, bx1 = sorted((self._box_start_x, self._box_end_x))
            brect = QRectF(max(pr.left(), bx0), pr.top(), min(pr.right(), bx1) - max(pr.left(), bx0), pr.height())
            painter.fillRect(brect, QColor(45, 212, 191, 35))
            painter.setPen(QPen(QColor("#2DD4BF"), 1.5, Qt.DashLine))
            painter.drawRect(brect)

        # Hover-over peak investigation cursor & floating HUD
        if self._hover_pos is not None and pr.contains(self._hover_pos) and not self._drag_active:
            hx = self._hover_pos.x()
            f_cur = self._x_to_freq(hx)
            rel_idx = int(np.clip(np.searchsorted(freqs, f_cur), 0, freqs.size - 1))
            # Snap to highest local peak within ±14 px of cursor for effortless peak investigation
            px_hz = (14.0 / max(1.0, pr.width())) * span_f
            win_lo = int(np.searchsorted(freqs, f_cur - px_hz, side="left"))
            win_hi = int(np.searchsorted(freqs, f_cur + px_hz, side="right"))
            if win_hi > win_lo:
                peak_l_idx = win_lo + int(np.argmax(l_vals[win_lo:win_hi]))
                peak_r_idx = win_lo + int(np.argmax(r_vals[win_lo:win_hi]))
            else:
                peak_l_idx = rel_idx
                peak_r_idx = rel_idx

            cx = _freq_to_x(float(freqs[rel_idx]))
            ly = _val_to_y(float(l_vals[rel_idx]))
            ry = _val_to_y(float(r_vals[rel_idx]))

            # Vertical crosshair
            painter.setPen(QPen(QColor(255, 255, 255, 110), 1.0, Qt.DashLine))
            painter.drawLine(QPointF(cx, pr.top()), QPointF(cx, pr.bottom()))

            # Dots on L and R curves at cursor
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor("#2DD4BF")))
            painter.drawEllipse(QPointF(cx, ly), 3.5, 3.5)
            painter.setBrush(QBrush(QColor("#F59E0B")))
            painter.drawEllipse(QPointF(cx, ry), 3.5, 3.5)

            # Peak snap rings (highest L & R peak near cursor)
            plx = _freq_to_x(float(freqs[peak_l_idx]))
            ply = _val_to_y(float(l_vals[peak_l_idx]))
            prx = _freq_to_x(float(freqs[peak_r_idx]))
            pry = _val_to_y(float(r_vals[peak_r_idx]))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor("#5EEAD4"), 1.5))
            painter.drawEllipse(QPointF(plx, ply), 5.5, 5.5)
            painter.setPen(QPen(QColor("#FBBF24"), 1.5))
            painter.drawEllipse(QPointF(prx, pry), 5.5, 5.5)

            # Floating HUD readout box
            unit = "dB SNR" if self._show_snr else "dBFS"
            pf_l = float(freqs[peak_l_idx])
            pf_r = float(freqs[peak_r_idx])
            line1 = f"Cursor {float(freqs[rel_idx]):.2f} Hz  |  L: {float(l_vals[rel_idx]):+.1f}  R: {float(r_vals[rel_idx]):+.1f} {unit}"
            line2 = f"Peak L: {pf_l:.2f} Hz ({float(l_vals[peak_l_idx]):+.1f})  •  Peak R: {pf_r:.2f} Hz ({float(r_vals[peak_r_idx]):+.1f})  •  Δ: {abs(pf_l - pf_r):.2f} Hz"
            hud_font = QFont("JetBrains Mono", 8)
            painter.setFont(hud_font)
            fm = painter.fontMetrics()
            box_w = min(pr.width() - 12.0, max(fm.horizontalAdvance(line1), fm.horizontalAdvance(line2)) + 16.0)
            box_h = 34.0
            box_x = pr.left() + 6.0 if hx > pr.center().x() else pr.right() - box_w - 6.0
            box_y = pr.top() + 6.0
            hud_rect = QRectF(box_x, box_y, box_w, box_h)
            painter.fillRect(hud_rect, QColor(14, 16, 19, 220))
            painter.setPen(QPen(QColor("#2DD4BF"), 1.0))
            painter.drawRect(hud_rect)
            painter.setPen(QColor("#E6EDF3"))
            painter.drawText(hud_rect.adjusted(7, 3, -5, -17), Qt.AlignLeft | Qt.AlignVCenter, line1)
            painter.setPen(QColor("#5EEAD4"))
            painter.drawText(hud_rect.adjusted(7, 17, -5, -2), Qt.AlignLeft | Qt.AlignVCenter, line2)

        # X labels
        painter.setFont(QFont("JetBrains Mono", 7))
        painter.setPen(QColor("#8B949E"))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            xx = pr.left() + frac * pr.width()
            fv = f_lo + frac * (f_hi - f_lo)
            painter.drawText(QRectF(xx - 30.0, pr.bottom() + 2.0, 60.0, 16.0), Qt.AlignCenter, f"{fv:.1f}Hz")

        painter.setPen(QPen(QColor("#2A3038"), 1.0))
        painter.drawRect(pr.adjusted(0.5, 0.5, -0.5, -0.5))


class SpectralAnalyzerDialog(QDialog):
    """Non-modal high-resolution spectral analyzer window for BinauralBuilder."""

    def __init__(self, parent=None, app_ref=None):
        super().__init__(parent)
        self.setWindowFlags(
            self.windowFlags()
            | Qt.Window
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
        )
        self.setWindowTitle("High-Resolution Spectral Analyzer")
        self.resize(1240, 820)

        self.app_ref = app_ref
        self._source: Optional[AudioSource] = None
        self._last_result: Optional[SpectrogramResult] = None
        self._last_slice: Optional[SpectrumSlice] = None
        self._last_peaks: List[BinauralPeakPair] = []

        self._job_counter: int = 0
        self._compute_worker: Optional[SpectralComputeWorker] = None
        self._retired_workers: List[SpectralComputeWorker] = []
        self._overview_worker: Optional[OverviewWorker] = None
        self._render_worker: Optional[InternalRenderWorker] = None
        self._welch_cache_key: Optional[tuple] = None

        # Short debounce timer for rapid wheel/keyboard navigation so UI stays 60fps
        self._nav_debounce_timer = QTimer(self)
        self._nav_debounce_timer.setSingleShot(True)
        self._nav_debounce_timer.setInterval(55)
        self._nav_debounce_timer.timeout.connect(self.trigger_analysis)

        # View history stack: list of (t0, t1, f0, f1) tuples
        self._view_history: List[Tuple[float, float, float, float]] = []
        self._view_history_idx: int = -1
        self._navigating_history: bool = False

        # Playback state
        self._audio_output = None
        self._audio_buffer = None
        self._play_start_s: float = 0.0
        self._play_sample_rate: int = 44100
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(40)
        self._play_timer.timeout.connect(self._update_playhead)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # --- Top Source, Time-Range & Transport Bar ---
        top_bar = QFrame()
        top_bar.setObjectName("transportBar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(8, 6, 8, 6)
        top_layout.setSpacing(6)

        self.load_file_btn = QPushButton("Load External File…")
        self.load_file_btn.setObjectName("primaryAction")
        self.load_file_btn.clicked.connect(self.load_external_file)
        top_layout.addWidget(self.load_file_btn)

        self.load_step_btn = QPushButton("Analyze Current Step")
        self.load_step_btn.clicked.connect(self.load_current_step)
        self.load_step_btn.setEnabled(self.app_ref is not None)
        top_layout.addWidget(self.load_step_btn)

        self.load_track_btn = QPushButton("Analyze Full Track")
        self.load_track_btn.clicked.connect(self.load_full_track)
        self.load_track_btn.setEnabled(self.app_ref is not None)
        top_layout.addWidget(self.load_track_btn)

        top_layout.addSpacing(8)

        # Selectable Time Range Controls
        top_layout.addWidget(QLabel("Range:"))
        self.start_time_spin = QDoubleSpinBox()
        self.start_time_spin.setRange(0.0, 86400.0)
        self.start_time_spin.setDecimals(2)
        self.start_time_spin.setSuffix(" s")
        self.start_time_spin.setMaximumWidth(92)
        self.start_time_spin.setToolTip("Start time of the analyzed segment (seconds)")
        top_layout.addWidget(self.start_time_spin)

        top_layout.addWidget(QLabel("to"))
        self.end_time_spin = QDoubleSpinBox()
        self.end_time_spin.setRange(0.0, 86400.0)
        self.end_time_spin.setDecimals(2)
        self.end_time_spin.setSuffix(" s")
        self.end_time_spin.setMaximumWidth(92)
        self.end_time_spin.setToolTip("End time of the analyzed segment (seconds)")
        top_layout.addWidget(self.end_time_spin)

        self.apply_range_btn = QPushButton("Analyze Range")
        self.apply_range_btn.clicked.connect(self.trigger_analysis)
        top_layout.addWidget(self.apply_range_btn)

        self.full_range_btn = QPushButton("Full")
        self.full_range_btn.setObjectName("toolAction")
        self.full_range_btn.setToolTip("Select the full track duration")
        self.full_range_btn.clicked.connect(self._select_full_time_range)
        top_layout.addWidget(self.full_range_btn)

        top_layout.addStretch(1)

        # Playback & Export
        self.play_btn = QPushButton("▶ Play Range")
        self.play_btn.setObjectName("toolAction")
        self.play_btn.clicked.connect(self.on_play_range)
        self.play_btn.setEnabled(QT_MULTIMEDIA_AVAILABLE)
        top_layout.addWidget(self.play_btn)

        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.setObjectName("toolAction")
        self.stop_btn.clicked.connect(self.on_stop_playback)
        self.stop_btn.setEnabled(False)
        top_layout.addWidget(self.stop_btn)

        self.export_peaks_btn = QPushButton("Export Peaks…")
        self.export_peaks_btn.setObjectName("toolAction")
        self.export_peaks_btn.clicked.connect(self.export_peaks_csv)
        top_layout.addWidget(self.export_peaks_btn)

        root.addWidget(top_bar)

        # --- Overview Minimap (Drag to select time range) ---
        self.overview_widget = WaveformOverviewWidget(self)
        self.overview_widget.rangeSelected.connect(self._on_overview_range_selected)
        root.addWidget(self.overview_widget)

        # --- Main Horizontal Splitter: Left Views | Right Control Dock ---
        main_split = QSplitter(Qt.Horizontal)
        root.addWidget(main_split, 1)

        # Left Vertical Splitter: Spectrogram (+ Graph Nav Toolbar) on top, Spectrum Slice + Peaks Table below
        left_split = QSplitter(Qt.Vertical)
        main_split.addWidget(left_split)

        spec_panel = QWidget()
        spec_vbox = QVBoxLayout(spec_panel)
        spec_vbox.setContentsMargins(0, 0, 0, 0)
        spec_vbox.setSpacing(4)

        # Graph Manipulation Toolbar
        nav_bar = QFrame()
        nav_bar.setObjectName("transportBar")
        nav_layout = QHBoxLayout(nav_bar)
        nav_layout.setContentsMargins(6, 3, 6, 3)
        nav_layout.setSpacing(4)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)

        self.tool_pan_btn = QToolButton()
        self.tool_pan_btn.setText("Pan / Drag")
        self.tool_pan_btn.setCheckable(True)
        self.tool_pan_btn.setChecked(True)
        self.tool_pan_btn.setToolTip("Left-drag spectrogram or axes to pan (Middle/Right-drag always pans)")
        self.tool_pan_btn.clicked.connect(lambda: self.set_graph_tool(SpectrogramCanvas.TOOL_PAN))

        self.tool_box_zoom_btn = QToolButton()
        self.tool_box_zoom_btn.setText("Box Zoom")
        self.tool_box_zoom_btn.setCheckable(True)
        self.tool_box_zoom_btn.setToolTip("Left-drag a rectangle to zoom into a Time × Frequency region (or Shift+Drag)")
        self.tool_box_zoom_btn.clicked.connect(lambda: self.set_graph_tool(SpectrogramCanvas.TOOL_BOX_ZOOM))

        self.tool_caliper_btn = QToolButton()
        self.tool_caliper_btn.setText("Δf Caliper")
        self.tool_caliper_btn.setCheckable(True)
        self.tool_caliper_btn.setToolTip("Left-drag between two points to measure exact Δf (Hz) and Δt (s) (or Alt+Drag)")
        self.tool_caliper_btn.clicked.connect(lambda: self.set_graph_tool(SpectrogramCanvas.TOOL_CALIPER))

        for btn in (self.tool_pan_btn, self.tool_box_zoom_btn, self.tool_caliper_btn):
            self._tool_group.addButton(btn)
            nav_layout.addWidget(btn)

        nav_layout.addSpacing(8)

        self.zoom_in_t_btn = QPushButton("T+")
        self.zoom_in_t_btn.setObjectName("toolAction")
        self.zoom_in_t_btn.setToolTip("Zoom In Time")
        self.zoom_in_t_btn.clicked.connect(lambda: self.zoom_time(0.65))
        nav_layout.addWidget(self.zoom_in_t_btn)

        self.zoom_out_t_btn = QPushButton("T−")
        self.zoom_out_t_btn.setObjectName("toolAction")
        self.zoom_out_t_btn.setToolTip("Zoom Out Time")
        self.zoom_out_t_btn.clicked.connect(lambda: self.zoom_time(1.55))
        nav_layout.addWidget(self.zoom_out_t_btn)

        self.zoom_in_f_btn = QPushButton("F+")
        self.zoom_in_f_btn.setObjectName("toolAction")
        self.zoom_in_f_btn.setToolTip("Zoom In Frequency")
        self.zoom_in_f_btn.clicked.connect(lambda: self.zoom_freq(0.65))
        nav_layout.addWidget(self.zoom_in_f_btn)

        self.zoom_out_f_btn = QPushButton("F−")
        self.zoom_out_f_btn.setObjectName("toolAction")
        self.zoom_out_f_btn.setToolTip("Zoom Out Frequency")
        self.zoom_out_f_btn.clicked.connect(lambda: self.zoom_freq(1.55))
        nav_layout.addWidget(self.zoom_out_f_btn)

        nav_layout.addSpacing(8)

        self.view_back_btn = QPushButton("←")
        self.view_back_btn.setObjectName("toolAction")
        self.view_back_btn.setToolTip("Previous View (Alt+Left)")
        self.view_back_btn.setEnabled(False)
        self.view_back_btn.clicked.connect(self.navigate_view_back)
        nav_layout.addWidget(self.view_back_btn)

        self.view_fwd_btn = QPushButton("→")
        self.view_fwd_btn.setObjectName("toolAction")
        self.view_fwd_btn.setToolTip("Next View (Alt+Right)")
        self.view_fwd_btn.setEnabled(False)
        self.view_fwd_btn.clicked.connect(self.navigate_view_forward)
        nav_layout.addWidget(self.view_fwd_btn)

        self.reset_view_btn = QPushButton("Reset View")
        self.reset_view_btn.setObjectName("toolAction")
        self.reset_view_btn.setToolTip("Reset Time & Frequency view (Home / Double-click)")
        self.reset_view_btn.clicked.connect(self.reset_view)
        nav_layout.addWidget(self.reset_view_btn)

        nav_layout.addStretch(1)
        spec_vbox.addWidget(nav_bar)

        self.spectrogram_canvas = SpectrogramCanvas(self)
        self.spectrogram_canvas.freqRangeRequested.connect(self._on_canvas_freq_zoom)
        self.spectrogram_canvas.timeRangeRequested.connect(self._on_overview_range_selected)
        self.spectrogram_canvas.viewportRangeRequested.connect(self._on_viewport_range_requested)
        self.spectrogram_canvas.resetViewRequested.connect(self.reset_view)
        self.spectrogram_canvas.cursorMoved.connect(self._on_cursor_readout)
        spec_vbox.addWidget(self.spectrogram_canvas, 1)

        left_split.addWidget(spec_panel)

        # Bottom Inspector: Spectrum Slice (Left) + Binaural Pairs Table (Right)
        bottom_split = QSplitter(Qt.Horizontal)
        left_split.addWidget(bottom_split)

        slice_container = QWidget()
        slice_vbox = QVBoxLayout(slice_container)
        slice_vbox.setContentsMargins(0, 0, 0, 0)
        slice_vbox.setSpacing(4)
        slice_hdr = QHBoxLayout()
        slice_hdr.setSpacing(3)
        lbl_slice = QLabel("WELCH SPECTRUM (L=Cyan, R=Amber)")
        lbl_slice.setObjectName("sectionTitle")
        slice_hdr.addWidget(lbl_slice)
        slice_hdr.addSpacing(6)

        self.slice_pan_left_btn = QPushButton("←")
        self.slice_pan_left_btn.setObjectName("toolAction")
        self.slice_pan_left_btn.setToolTip("Pan Welch spectrum lower in frequency")
        self.slice_pan_left_btn.clicked.connect(lambda: self.pan_view(freq_frac=-0.25))
        slice_hdr.addWidget(self.slice_pan_left_btn)

        self.slice_pan_right_btn = QPushButton("→")
        self.slice_pan_right_btn.setObjectName("toolAction")
        self.slice_pan_right_btn.setToolTip("Pan Welch spectrum higher in frequency")
        self.slice_pan_right_btn.clicked.connect(lambda: self.pan_view(freq_frac=0.25))
        slice_hdr.addWidget(self.slice_pan_right_btn)

        self.slice_zoom_in_btn = QPushButton("+")
        self.slice_zoom_in_btn.setObjectName("toolAction")
        self.slice_zoom_in_btn.setToolTip("Zoom in frequency")
        self.slice_zoom_in_btn.clicked.connect(lambda: self.zoom_freq(0.6))
        slice_hdr.addWidget(self.slice_zoom_in_btn)

        self.slice_zoom_out_btn = QPushButton("−")
        self.slice_zoom_out_btn.setObjectName("toolAction")
        self.slice_zoom_out_btn.setToolTip("Zoom out frequency")
        self.slice_zoom_out_btn.clicked.connect(lambda: self.zoom_freq(1.65))
        slice_hdr.addWidget(self.slice_zoom_out_btn)

        self.slice_reset_btn = QPushButton("Reset")
        self.slice_reset_btn.setObjectName("toolAction")
        self.slice_reset_btn.setToolTip("Reset frequency range (0–1000 Hz)")
        self.slice_reset_btn.clicked.connect(self._reset_freq_band)
        slice_hdr.addWidget(self.slice_reset_btn)

        slice_hdr.addStretch(1)
        self.slice_snr_check = QCheckBox("Local SNR")
        self.slice_snr_check.setToolTip("Toggle Local SNR (noise-subtracted dB) on Welch spectrum")
        self.slice_snr_check.toggled.connect(self._refresh_slice_display)
        slice_hdr.addWidget(self.slice_snr_check)
        slice_vbox.addLayout(slice_hdr)
        self.spectrum_slice_canvas = SpectrumSliceCanvas(self)
        self.spectrum_slice_canvas.freqRangeRequested.connect(self._on_canvas_freq_zoom)
        self.spectrum_slice_canvas.resetFreqRequested.connect(self._reset_freq_band)
        self.spectrum_slice_canvas.cursorMoved.connect(self._on_cursor_readout)
        slice_vbox.addWidget(self.spectrum_slice_canvas, 1)
        bottom_split.addWidget(slice_container)

        peaks_container = QWidget()
        peaks_vbox = QVBoxLayout(peaks_container)
        peaks_vbox.setContentsMargins(0, 0, 0, 0)
        peaks_vbox.setSpacing(4)
        peaks_hdr = QHBoxLayout()
        lbl_peaks = QLabel("DETECTED BINAURAL PAIRS (Click to Zoom)")
        lbl_peaks.setObjectName("sectionTitle")
        peaks_hdr.addWidget(lbl_peaks)
        peaks_hdr.addStretch(1)
        peaks_vbox.addLayout(peaks_hdr)

        self.peaks_table = QTableWidget(0, 6)
        self.peaks_table.setHorizontalHeaderLabels(
            ["Left (Hz)", "Right (Hz)", "Beat Δ (Hz)", "L (dBFS)", "R (dBFS)", "SNR (dB)"]
        )
        self.peaks_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.peaks_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.peaks_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.peaks_table.cellClicked.connect(self._on_peak_row_clicked)
        peaks_vbox.addWidget(self.peaks_table, 1)
        bottom_split.addWidget(peaks_container)
        bottom_split.setSizes([520, 420])

        left_split.setSizes([470, 210])

        # --- Right Control Dock (Scrollable Collapsible Panels) ---
        dock_scroll = QScrollArea()
        dock_scroll.setWidgetResizable(True)
        dock_scroll.setMinimumWidth(260)
        dock_scroll.setMaximumWidth(340)
        dock_widget = QWidget()
        dock_layout = QVBoxLayout(dock_widget)
        dock_layout.setContentsMargins(4, 0, 4, 0)
        dock_layout.setSpacing(8)
        dock_layout.setAlignment(Qt.AlignTop)

        # Panel 1: Transform & Resolution
        res_box = CollapsibleBox("Transform & Resolution", dock_widget, expanded=True)
        res_form = QFormLayout()
        res_form.setContentsMargins(8, 6, 8, 6)
        res_form.setSpacing(6)

        self.mode_combo = QComboBox()
        for m in ALL_MODES:
            self.mode_combo.addItem(MODE_LABELS[m], m)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        res_form.addRow("Mode:", self.mode_combo)

        self.channel_combo = QComboBox()
        for ch_key, ch_lbl in CHANNEL_LABELS.items():
            self.channel_combo.addItem(ch_lbl, ch_key)
        self.channel_combo.currentIndexChanged.connect(self.trigger_analysis)
        res_form.addRow("Channel:", self.channel_combo)

        self.window_size_combo = QComboBox()
        for ws in WINDOW_SIZES:
            self.window_size_combo.addItem(str(ws), ws)
        self.window_size_combo.setCurrentText("8192")
        self.window_size_combo.currentIndexChanged.connect(self.trigger_analysis)
        res_form.addRow("Window Size:", self.window_size_combo)

        self.zero_pad_combo = QComboBox()
        for zp in ZERO_PAD_FACTORS:
            self.zero_pad_combo.addItem(f"{zp}x", zp)
        self.zero_pad_combo.setCurrentText("2x")
        self.zero_pad_combo.currentIndexChanged.connect(self.trigger_analysis)
        res_form.addRow("Zero-Pad:", self.zero_pad_combo)

        self.overlap_combo = QComboBox()
        for ov in OVERLAP_OPTIONS:
            self.overlap_combo.addItem(f"{ov * 100:.2f}%".rstrip("0").rstrip(".") + "%", ov)
        self.overlap_combo.setCurrentIndex(1)  # 75%
        self.overlap_combo.currentIndexChanged.connect(self.trigger_analysis)
        res_form.addRow("Overlap:", self.overlap_combo)

        self.window_func_combo = QComboBox()
        self.window_func_combo.addItems(WINDOW_OPTIONS)
        self.window_func_combo.currentIndexChanged.connect(self.trigger_analysis)
        res_form.addRow("Window:", self.window_func_combo)

        self.fmin_spin = QDoubleSpinBox()
        self.fmin_spin.setRange(0.0, 96000.0)
        self.fmin_spin.setDecimals(1)
        self.fmin_spin.setValue(0.0)
        self.fmin_spin.setSuffix(" Hz")
        res_form.addRow("Min Freq:", self.fmin_spin)

        self.fmax_spin = QDoubleSpinBox()
        self.fmax_spin.setRange(1.0, 96000.0)
        self.fmax_spin.setDecimals(1)
        self.fmax_spin.setValue(1000.0)
        self.fmax_spin.setSuffix(" Hz")
        res_form.addRow("Max Freq:", self.fmax_spin)

        freq_btn_row = QHBoxLayout()
        apply_freq_btn = QPushButton("Apply Band")
        apply_freq_btn.clicked.connect(self.trigger_analysis)
        reset_freq_btn = QPushButton("Reset")
        reset_freq_btn.setObjectName("toolAction")
        reset_freq_btn.clicked.connect(self._reset_freq_band)
        freq_btn_row.addWidget(apply_freq_btn)
        freq_btn_row.addWidget(reset_freq_btn)
        res_form.addRow("", freq_btn_row)

        self.bin_info_label = QLabel("Δf: —")
        self.bin_info_label.setObjectName("mutedLabel")
        res_form.addRow("Resolution:", self.bin_info_label)

        res_box.setContentLayout(res_form)
        dock_layout.addWidget(res_box)

        # Panel 2: Display & Contrast (instant, no FFT recompute)
        disp_box = CollapsibleBox("Display & Contrast", dock_widget, expanded=True)
        disp_form = QFormLayout()
        disp_form.setContentsMargins(8, 6, 8, 6)
        disp_form.setSpacing(6)

        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(COLORMAP_NAMES)
        self.colormap_combo.currentIndexChanged.connect(self._update_display_only)
        disp_form.addRow("Colormap:", self.colormap_combo)

        self.vmin_slider = QSlider(Qt.Horizontal)
        self.vmin_slider.setRange(-140, 40)
        self.vmin_slider.setValue(-110)
        self.vmin_slider.valueChanged.connect(self._update_display_only)
        self.vmin_val_lbl = QLabel("-110")
        vmin_row = QHBoxLayout()
        vmin_row.addWidget(self.vmin_slider, 1)
        vmin_row.addWidget(self.vmin_val_lbl)
        disp_form.addRow("Floor:", vmin_row)

        self.vmax_slider = QSlider(Qt.Horizontal)
        self.vmax_slider.setRange(-120, 60)
        self.vmax_slider.setValue(-10)
        self.vmax_slider.valueChanged.connect(self._update_display_only)
        self.vmax_val_lbl = QLabel("-10")
        vmax_row = QHBoxLayout()
        vmax_row.addWidget(self.vmax_slider, 1)
        vmax_row.addWidget(self.vmax_val_lbl)
        disp_form.addRow("Ceiling:", vmax_row)

        self.gamma_slider = QSlider(Qt.Horizontal)
        self.gamma_slider.setRange(25, 300)
        self.gamma_slider.setValue(100)
        self.gamma_slider.valueChanged.connect(self._update_display_only)
        self.gamma_val_lbl = QLabel("1.00")
        gamma_row = QHBoxLayout()
        gamma_row.addWidget(self.gamma_slider, 1)
        gamma_row.addWidget(self.gamma_val_lbl)
        disp_form.addRow("Gamma:", gamma_row)

        self.log_freq_check = QCheckBox("Logarithmic Frequency Axis")
        self.log_freq_check.toggled.connect(self._update_display_only)
        disp_form.addRow("", self.log_freq_check)

        self.show_peaks_check = QCheckBox("Overlay Detected Peaks")
        self.show_peaks_check.setChecked(True)
        self.show_peaks_check.toggled.connect(
            lambda checked: self.spectrogram_canvas.set_show_peaks(checked)
        )
        disp_form.addRow("", self.show_peaks_check)

        disp_box.setContentLayout(disp_form)
        dock_layout.addWidget(disp_box)

        # Panel 3: Subtle Signal & Peak Detection
        peak_box = CollapsibleBox("Subtle Signal & Beat Finder", dock_widget, expanded=True)
        peak_form = QFormLayout()
        peak_form.setContentsMargins(8, 6, 8, 6)
        peak_form.setSpacing(6)

        self.snr_median_spin = QSpinBox()
        self.snr_median_spin.setRange(7, 251)
        self.snr_median_spin.setSingleStep(4)
        self.snr_median_spin.setValue(31)
        self.snr_median_spin.setToolTip("Sliding median width (bins) for noise-floor estimation")
        peak_form.addRow("Floor Kernel:", self.snr_median_spin)

        self.min_snr_spin = QDoubleSpinBox()
        self.min_snr_spin.setRange(1.0, 60.0)
        self.min_snr_spin.setDecimals(1)
        self.min_snr_spin.setValue(8.0)
        self.min_snr_spin.setSuffix(" dB")
        peak_form.addRow("Min SNR:", self.min_snr_spin)

        self.max_beat_spin = QDoubleSpinBox()
        self.max_beat_spin.setRange(0.5, 200.0)
        self.max_beat_spin.setDecimals(1)
        self.max_beat_spin.setValue(45.0)
        self.max_beat_spin.setSuffix(" Hz")
        peak_form.addRow("Max Beat Δ:", self.max_beat_spin)

        detect_btn = QPushButton("Re-run Detection")
        detect_btn.clicked.connect(self.trigger_analysis)
        peak_form.addRow("", detect_btn)

        peak_box.setContentLayout(peak_form)
        dock_layout.addWidget(peak_box)
        dock_layout.addStretch(1)

        dock_scroll.setWidget(dock_widget)
        main_split.addWidget(dock_scroll)
        main_split.setSizes([930, 290])

        # --- Bottom Readout / Status Bar ---
        status_frame = QFrame()
        status_frame.setObjectName("transportBar")
        status_row = QHBoxLayout(status_frame)
        status_row.setContentsMargins(8, 4, 8, 4)
        self.source_info_label = QLabel("No audio loaded.")
        self.source_info_label.setObjectName("mutedLabel")
        self.cursor_readout_label = QLabel(
            "Drag: Pan  •  Wheel: Freq Zoom  •  Ctrl+Wheel: Time Zoom  •  Shift+Wheel: Scroll Time  •  Shift+Drag: Box Zoom  •  Alt+Drag: Δf Caliper"
        )
        self.cursor_readout_label.setObjectName("monoTimeLabel")
        status_row.addWidget(self.source_info_label)
        status_row.addStretch(1)
        status_row.addWidget(self.cursor_readout_label)
        root.addWidget(status_frame)

    # ------------------------------------------------------------------
    # Source Loading
    # ------------------------------------------------------------------
    def set_audio_source(self, source: AudioSource) -> None:
        self.on_stop_playback()
        if self._source is not None:
            self._source.close()
        self._source = source

        dur = source.duration_seconds
        sr = source.sample_rate
        self.start_time_spin.setRange(0.0, dur)
        self.end_time_spin.setRange(0.0, dur)
        self.fmin_spin.setRange(0.0, 0.5 * sr)
        self.fmax_spin.setRange(1.0, 0.5 * sr)

        # For long external files, select an initial 30s window so display is instant
        init_end = min(dur, 30.0) if dur > 45.0 else dur
        self.start_time_spin.setValue(0.0)
        self.end_time_spin.setValue(init_end)
        self.overview_widget.set_selection(0.0, init_end)
        self._view_history = []
        self._view_history_idx = -1
        self._push_view_history(0.0, init_end, float(self.fmin_spin.value()), float(self.fmax_spin.value()))

        self.source_info_label.setText(
            f"{source.label}  •  {sr / 1000.0:g} kHz  •  {_format_time_s(dur)}"
        )
        self.setWindowTitle(f"Spectral Analyzer — {source.label}")

        # Compute minimap overview off-thread
        self._job_counter += 1
        ov_job = self._job_counter
        if self._overview_worker is not None and self._overview_worker.isRunning():
            self._overview_worker.requestInterruption()
            self._overview_worker.wait(500)
        self._overview_worker = OverviewWorker(ov_job, source, num_bins=1200, parent=self)
        self._overview_worker.overviewReady.connect(self._on_overview_ready)
        self._overview_worker.start()

        self.trigger_analysis()

    def load_buffer(
        self,
        audio: NDArray[np.floating],
        sample_rate: float,
        label: str = "Internal Buffer",
        step_markers: Sequence[StepMarker] = (),
        channel_major: Optional[bool] = None,
    ) -> None:
        source = BufferAudioSource(
            audio,
            sample_rate,
            label=label,
            step_markers=step_markers,
            channel_major=channel_major,
        )
        self.set_audio_source(source)

    def load_external_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Audio File for Spectral Analysis",
            "",
            "Audio Files (*.wav *.flac *.ogg *.mp3 *.m4a);;All Files (*)",
        )
        if not path:
            return
        from PyQt5.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            source = FileAudioSource(path)
            self.set_audio_source(source)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Could not open audio file:\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def load_current_step(self) -> None:
        if self.app_ref is None:
            return
        step_idx = self.app_ref.get_selected_step_index()
        if step_idx is None:
            QMessageBox.information(self, "Analyze Step", "Select a single step in the Track Editor first.")
            return
        self._start_internal_render(step_index=step_idx, label=f"Step {step_idx + 1}")

    def load_full_track(self) -> None:
        if self.app_ref is None:
            return
        self._start_internal_render(step_index=None, label="Full Track")

    def _start_internal_render(self, *, step_index: Optional[int], label: str) -> None:
        if self._render_worker is not None and self._render_worker.isRunning():
            self._render_worker.requestInterruption()
            self._render_worker.wait(500)
        self.source_info_label.setText(f"Rendering {label}…")
        self._render_worker = InternalRenderWorker(
            self.app_ref.track_data,
            step_index=step_index,
            label=label,
            parent=self,
        )
        self._render_worker.renderReady.connect(self.set_audio_source)
        self._render_worker.errorOccurred.connect(
            lambda err: QMessageBox.critical(self, "Render Error", err)
        )
        self._render_worker.start()

    # ------------------------------------------------------------------
    # Analysis & Display
    # ------------------------------------------------------------------
    def current_config(self) -> AnalysisConfig:
        return AnalysisConfig(
            mode=str(self.mode_combo.currentData()),
            channel=str(self.channel_combo.currentData()),
            window_size=int(self.window_size_combo.currentData()),
            zero_pad_factor=int(self.zero_pad_combo.currentData()),
            overlap=float(self.overlap_combo.currentData()),
            window_name=str(self.window_func_combo.currentText()),
            freq_min_hz=float(self.fmin_spin.value()),
            freq_max_hz=float(self.fmax_spin.value()),
            snr_median_bins=int(self.snr_median_spin.value()),
        )

    def _on_mode_changed(self) -> None:
        mode = str(self.mode_combo.currentData())
        # Auto-apply sensible display range when switching between unit domains
        self.vmin_slider.blockSignals(True)
        self.vmax_slider.blockSignals(True)
        if mode == MODE_LOCAL_SNR:
            self.vmin_slider.setValue(0)
            self.vmax_slider.setValue(30)
        elif mode == MODE_COHERENCE:
            self.vmin_slider.setValue(0)
            self.vmax_slider.setValue(100)
        elif mode in (MODE_PHASE, MODE_IPD):
            self.vmin_slider.setValue(-31)
            self.vmax_slider.setValue(31)
        else:
            self.vmin_slider.setValue(-110)
            self.vmax_slider.setValue(-10)
        self.vmin_slider.blockSignals(False)
        self.vmax_slider.blockSignals(False)
        self.trigger_analysis()

    def _effective_vmin_vmax(self, mode: str) -> Tuple[float, float]:
        if mode == MODE_COHERENCE:
            return self.vmin_slider.value() / 100.0, max(0.05, self.vmax_slider.value() / 100.0)
        if mode in (MODE_PHASE, MODE_IPD):
            return -math.pi, math.pi
        v0 = float(self.vmin_slider.value())
        v1 = float(self.vmax_slider.value())
        if v1 <= v0:
            v1 = v0 + 1.0
        return v0, v1

    def trigger_analysis(self) -> None:
        if self._source is None:
            return
        self._nav_debounce_timer.stop()
        cfg = self.current_config()
        sr = self._source.sample_rate
        n_fft = cfg.window_size * cfg.zero_pad_factor
        df = sr / float(max(1, n_fft))
        dt_ms = 1000.0 * cfg.window_size * (1.0 - cfg.overlap) / max(1.0, sr)
        self.bin_info_label.setText(f"Δf: {df:.3f} Hz  •  hop: {dt_ms:.1f} ms")

        start_s = float(self.start_time_spin.value())
        end_s = float(self.end_time_spin.value())
        if end_s <= start_s:
            end_s = min(self._source.duration_seconds, start_s + 1.0)
        self.overview_widget.set_selection(start_s, end_s)

        # Reuse cached Welch spectrum when only frequency bounds or display mode changed
        welch_key = (
            id(self._source),
            round(start_s, 4),
            round(end_s, 4),
            cfg.window_size,
            cfg.zero_pad_factor,
            round(cfg.overlap, 4),
            cfg.window_name,
            cfg.snr_median_bins,
        )
        cached_welch = self._last_slice if (self._welch_cache_key == welch_key and self._last_slice is not None) else None
        self._pending_welch_key = welch_key

        self._job_counter += 1
        job_id = self._job_counter

        # Non-blocking retirement of any running worker so click/drag/wheel never stalls UI
        prev = self._compute_worker
        if prev is not None and prev.isRunning():
            prev.requestInterruption()
            try:
                prev.resultReady.disconnect()
                prev.errorOccurred.disconnect()
            except Exception:
                pass
            self._retired_workers.append(prev)
            prev.finished.connect(
                lambda w=prev: self._retired_workers.remove(w) if w in self._retired_workers else None
            )

        self._compute_worker = SpectralComputeWorker(
            job_id,
            self._source,
            start_s,
            end_s,
            cfg,
            detect_peaks=True,
            min_snr_db=float(self.min_snr_spin.value()),
            max_beat_hz=float(self.max_beat_spin.value()),
            cached_welch=cached_welch,
            parent=self,
        )
        self._compute_worker.resultReady.connect(self._on_analysis_ready)
        self._compute_worker.errorOccurred.connect(self._on_analysis_error)
        self._compute_worker.start()

    def _on_overview_ready(self, job_id: int, mins, maxs) -> None:
        if self._source is None:
            return
        self.overview_widget.set_overview(
            mins, maxs, self._source.duration_seconds, self._source.step_markers
        )

    def _on_analysis_ready(
        self,
        job_id: int,
        spec: SpectrogramResult,
        welch: SpectrumSlice,
        pairs: List[BinauralPeakPair],
    ) -> None:
        if job_id != self._job_counter:
            return
        self._last_result = spec
        self._last_slice = welch
        self._welch_cache_key = getattr(self, "_pending_welch_key", None)
        self._last_peaks = list(pairs)

        vmin, vmax = self._effective_vmin_vmax(spec.mode)
        gamma = self.gamma_slider.value() / 100.0
        self.vmin_val_lbl.setText(f"{vmin:.1f}")
        self.vmax_val_lbl.setText(f"{vmax:.1f}")
        self.gamma_val_lbl.setText(f"{gamma:.2f}")

        self.spectrogram_canvas.set_result(
            spec,
            vmin=vmin,
            vmax=vmax,
            colormap=self.colormap_combo.currentText(),
            gamma=gamma,
            log_freq=self.log_freq_check.isChecked(),
        )
        self.spectrogram_canvas.set_peaks(pairs, self.show_peaks_check.isChecked())
        self._refresh_slice_display()
        self._populate_peaks_table(pairs)

    def _on_analysis_error(self, job_id: int, err: str) -> None:
        if job_id == self._job_counter:
            self.cursor_readout_label.setText(f"Analysis error: {err}")

    def _update_display_only(self) -> None:
        mode = self._last_result.mode if self._last_result else str(self.mode_combo.currentData())
        vmin, vmax = self._effective_vmin_vmax(mode)
        gamma = self.gamma_slider.value() / 100.0
        self.vmin_val_lbl.setText(f"{vmin:.1f}")
        self.vmax_val_lbl.setText(f"{vmax:.1f}")
        self.gamma_val_lbl.setText(f"{gamma:.2f}")
        self.spectrogram_canvas.set_display_params(
            vmin=vmin,
            vmax=vmax,
            colormap=self.colormap_combo.currentText(),
            gamma=gamma,
            log_freq=self.log_freq_check.isChecked(),
        )

    def _refresh_slice_display(self) -> None:
        self.spectrum_slice_canvas.set_slice(
            self._last_slice,
            float(self.fmin_spin.value()),
            float(self.fmax_spin.value()),
            show_snr=self.slice_snr_check.isChecked(),
        )

    def _populate_peaks_table(self, pairs: Sequence[BinauralPeakPair]) -> None:
        self.peaks_table.setRowCount(len(pairs))
        for row, p in enumerate(pairs):
            vals = [
                f"{p.freq_left_hz:.3f}",
                f"{p.freq_right_hz:.3f}",
                f"{p.beat_hz:.3f}",
                f"{p.amp_left_db:.1f}",
                f"{p.amp_right_db:.1f}",
                f"{p.snr_db:.1f}",
            ]
            for col, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.peaks_table.setItem(row, col, item)

    # ------------------------------------------------------------------
    # Interactive Navigation, View History & Export
    # ------------------------------------------------------------------
    def set_graph_tool(self, mode: str) -> None:
        self.spectrogram_canvas.set_tool_mode(mode)
        if mode == SpectrogramCanvas.TOOL_PAN:
            self.tool_pan_btn.setChecked(True)
        elif mode == SpectrogramCanvas.TOOL_BOX_ZOOM:
            self.tool_box_zoom_btn.setChecked(True)
        elif mode == SpectrogramCanvas.TOOL_CALIPER:
            self.tool_caliper_btn.setChecked(True)

    def _update_history_buttons(self) -> None:
        self.view_back_btn.setEnabled(self._view_history_idx > 0)
        self.view_fwd_btn.setEnabled(
            0 <= self._view_history_idx < len(self._view_history) - 1
        )

    def _push_view_history(self, t0: float, t1: float, f0: float, f1: float) -> None:
        if self._navigating_history:
            return
        entry = (round(t0, 4), round(t1, 4), round(f0, 3), round(f1, 3))
        if (
            0 <= self._view_history_idx < len(self._view_history)
            and self._view_history[self._view_history_idx] == entry
        ):
            return
        # Truncate forward history
        self._view_history = self._view_history[: self._view_history_idx + 1]
        self._view_history.append(entry)
        if len(self._view_history) > 50:
            self._view_history.pop(0)
        self._view_history_idx = len(self._view_history) - 1
        self._update_history_buttons()

    def _apply_viewport(
        self,
        t0: float,
        t1: float,
        f0: float,
        f1: float,
        *,
        record_history: bool = True,
        debounce: bool = False,
    ) -> None:
        if self._source is None:
            return
        dur = max(0.05, self._source.duration_seconds)
        nyq = 0.5 * self._source.sample_rate

        span_t = max(0.05, min(dur, float(t1) - float(t0)))
        nt0 = max(0.0, min(dur - span_t, float(t0)))
        nt1 = min(dur, nt0 + span_t)

        span_f = max(2.0, min(nyq, float(f1) - float(f0)))
        nf0 = max(0.0, min(nyq - span_f, float(f0)))
        nf1 = min(nyq, nf0 + span_f)

        self.start_time_spin.setValue(nt0)
        self.end_time_spin.setValue(nt1)
        self.fmin_spin.setValue(nf0)
        self.fmax_spin.setValue(nf1)
        self.overview_widget.set_selection(nt0, nt1)

        # Immediate 60fps visual preview on both spectrogram and Welch slice!
        self.spectrogram_canvas.set_preview_viewport(nt0, nt1, nf0, nf1)
        self._refresh_slice_display()

        if record_history:
            self._push_view_history(nt0, nt1, nf0, nf1)
        if debounce:
            self._nav_debounce_timer.start()
        else:
            self.trigger_analysis()

    def _on_viewport_range_requested(
        self, start_s: float, end_s: float, f_lo: float, f_hi: float
    ) -> None:
        self._apply_viewport(start_s, end_s, f_lo, f_hi, record_history=True)

    def _on_overview_range_selected(self, start_s: float, end_s: float) -> None:
        if self._source is None:
            return
        self._apply_viewport(
            start_s,
            end_s,
            float(self.fmin_spin.value()),
            float(self.fmax_spin.value()),
            record_history=True,
        )

    def _select_full_time_range(self) -> None:
        if self._source is None:
            return
        self._apply_viewport(
            0.0,
            self._source.duration_seconds,
            float(self.fmin_spin.value()),
            float(self.fmax_spin.value()),
            record_history=True,
        )

    def _on_canvas_freq_zoom(self, f_lo: float, f_hi: float) -> None:
        if self._source is None:
            return
        self._apply_viewport(
            float(self.start_time_spin.value()),
            float(self.end_time_spin.value()),
            f_lo,
            f_hi,
            record_history=True,
        )

    def zoom_time(self, factor: float) -> None:
        if self._source is None:
            return
        t0 = float(self.start_time_spin.value())
        t1 = float(self.end_time_spin.value())
        mid = 0.5 * (t0 + t1)
        half = max(0.1, 0.5 * (t1 - t0) * float(factor))
        self._apply_viewport(
            mid - half,
            mid + half,
            float(self.fmin_spin.value()),
            float(self.fmax_spin.value()),
            record_history=True,
        )

    def zoom_freq(self, factor: float) -> None:
        if self._source is None:
            return
        f0 = float(self.fmin_spin.value())
        f1 = float(self.fmax_spin.value())
        mid = 0.5 * (f0 + f1)
        half = max(1.0, 0.5 * (f1 - f0) * float(factor))
        self._apply_viewport(
            float(self.start_time_spin.value()),
            float(self.end_time_spin.value()),
            mid - half,
            mid + half,
            record_history=True,
        )

    def pan_view(self, time_frac: float = 0.0, freq_frac: float = 0.0) -> None:
        if self._source is None:
            return
        t0, t1 = float(self.start_time_spin.value()), float(self.end_time_spin.value())
        f0, f1 = float(self.fmin_spin.value()), float(self.fmax_spin.value())
        dt = (t1 - t0) * float(time_frac)
        df = (f1 - f0) * float(freq_frac)
        self._apply_viewport(t0 + dt, t1 + dt, f0 + df, f1 + df, record_history=True)

    def navigate_view_back(self) -> None:
        if self._view_history_idx <= 0:
            return
        self._view_history_idx -= 1
        t0, t1, f0, f1 = self._view_history[self._view_history_idx]
        self._navigating_history = True
        try:
            self._apply_viewport(t0, t1, f0, f1, record_history=False)
        finally:
            self._navigating_history = False
            self._update_history_buttons()

    def navigate_view_forward(self) -> None:
        if self._view_history_idx >= len(self._view_history) - 1:
            return
        self._view_history_idx += 1
        t0, t1, f0, f1 = self._view_history[self._view_history_idx]
        self._navigating_history = True
        try:
            self._apply_viewport(t0, t1, f0, f1, record_history=False)
        finally:
            self._navigating_history = False
            self._update_history_buttons()

    def reset_view(self) -> None:
        if self._source is None:
            return
        dur = self._source.duration_seconds
        init_end = min(dur, 30.0) if dur > 45.0 else dur
        self._apply_viewport(0.0, init_end, 0.0, 1000.0, record_history=True)

    def _reset_freq_band(self) -> None:
        if self._source is None:
            return
        self._apply_viewport(
            float(self.start_time_spin.value()),
            float(self.end_time_spin.value()),
            0.0,
            1000.0,
            record_history=True,
        )

    def keyPressEvent(self, event) -> None:
        key = event.key()
        mods = event.modifiers()
        if mods & Qt.AltModifier and key == Qt.Key_Left:
            self.navigate_view_back()
            return
        if mods & Qt.AltModifier and key == Qt.Key_Right:
            self.navigate_view_forward()
            return
        if key in (Qt.Key_Plus, Qt.Key_Equal):
            if mods & Qt.ControlModifier:
                self.zoom_time(0.65)
            else:
                self.zoom_freq(0.65)
            return
        if key == Qt.Key_Minus:
            if mods & Qt.ControlModifier:
                self.zoom_time(1.55)
            else:
                self.zoom_freq(1.55)
            return
        if key in (Qt.Key_Home, Qt.Key_0):
            self.reset_view()
            return
        if key == Qt.Key_Left:
            self.pan_view(time_frac=-0.2)
            return
        if key == Qt.Key_Right:
            self.pan_view(time_frac=0.2)
            return
        if key == Qt.Key_Up:
            self.pan_view(freq_frac=0.2)
            return
        if key == Qt.Key_Down:
            self.pan_view(freq_frac=-0.2)
            return
        super().keyPressEvent(event)

    def _on_peak_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._last_peaks):
            pair = self._last_peaks[row]
            center = 0.5 * (pair.freq_left_hz + pair.freq_right_hz)
            half = max(25.0, pair.beat_hz * 2.5)
            self._on_canvas_freq_zoom(max(0.0, center - half), center + half)

    def _on_cursor_readout(self, text: str) -> None:
        self.cursor_readout_label.setText(text)

    def export_peaks_csv(self) -> None:
        if not self._last_peaks:
            QMessageBox.information(self, "Export Peaks", "No detected binaural pairs to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Detected Binaural Pairs", "binaural_peaks.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["freq_left_hz", "freq_right_hz", "beat_hz", "amp_left_db", "amp_right_db", "snr_db"])
            for p in self._last_peaks:
                writer.writerow([
                    f"{p.freq_left_hz:.4f}",
                    f"{p.freq_right_hz:.4f}",
                    f"{p.beat_hz:.4f}",
                    f"{p.amp_left_db:.2f}",
                    f"{p.amp_right_db:.2f}",
                    f"{p.snr_db:.2f}",
                ])

    # ------------------------------------------------------------------
    # Audio Auditioning (Selected Time Range)
    # ------------------------------------------------------------------
    def on_play_range(self) -> None:
        if not QT_MULTIMEDIA_AVAILABLE or self._source is None:
            return
        self.on_stop_playback()
        start_s = float(self.start_time_spin.value())
        end_s = float(self.end_time_spin.value())
        # Cap single-buffer preview playback to 120s for safety
        end_s = min(end_s, start_s + 120.0)
        audio_2xn, start_frame = self._source.read_time_range(start_s, end_s)
        if audio_2xn.shape[1] == 0:
            return

        sr = int(round(self._source.sample_rate))
        interleaved = np.clip(audio_2xn.T, -1.0, 1.0)
        pcm16 = (interleaved * 32767.0).astype(np.int16).tobytes()

        fmt = QAudioFormat()
        fmt.setCodec("audio/pcm")
        fmt.setSampleRate(sr)
        fmt.setSampleSize(16)
        fmt.setChannelCount(2)
        fmt.setByteOrder(QAudioFormat.LittleEndian)
        fmt.setSampleType(QAudioFormat.SignedInt)

        dev = QAudioDeviceInfo.defaultOutputDevice()
        if not dev.isFormatSupported(fmt):
            QMessageBox.warning(self, "Audio Playback", "Output device does not support 16-bit stereo PCM at this sample rate.")
            return

        self._play_start_s = float(start_frame) / float(sr)
        self._play_sample_rate = sr
        self._audio_output = QAudioOutput(fmt, self)
        self._audio_output.stateChanged.connect(self._on_audio_state_changed)
        self._audio_buffer = QBuffer(self)
        self._audio_buffer.setData(pcm16)
        self._audio_buffer.open(QIODevice.ReadOnly)
        self._audio_output.start(self._audio_buffer)
        self.stop_btn.setEnabled(True)
        self._play_timer.start()

    def on_stop_playback(self) -> None:
        self._play_timer.stop()
        if self._audio_output is not None:
            self._audio_output.stop()
            self._audio_output = None
        if self._audio_buffer is not None:
            self._audio_buffer.close()
            self._audio_buffer = None
        self.stop_btn.setEnabled(False)
        self.overview_widget.set_playhead(None)
        self.spectrogram_canvas.set_playhead(None)

    def _on_audio_state_changed(self, state) -> None:
        if QT_MULTIMEDIA_AVAILABLE and state in (QAudio.IdleState, QAudio.StoppedState):
            self.on_stop_playback()

    def _update_playhead(self) -> None:
        if self._audio_output is None or self._audio_buffer is None:
            return
        pos_bytes = self._audio_buffer.pos()
        frames = pos_bytes / 4.0  # 2 ch * 2 bytes
        cur_s = self._play_start_s + frames / float(max(1, self._play_sample_rate))
        self.overview_widget.set_playhead(cur_s)
        self.spectrogram_canvas.set_playhead(cur_s)

    def closeEvent(self, event) -> None:
        self._nav_debounce_timer.stop()
        self.on_stop_playback()
        all_workers = [self._compute_worker, self._overview_worker, self._render_worker, *self._retired_workers]
        for w in all_workers:
            if w is not None and w.isRunning():
                w.requestInterruption()
                w.wait(500)
        self._retired_workers.clear()
        if self._source is not None:
            self._source.close()
            self._source = None
        super().closeEvent(event)
