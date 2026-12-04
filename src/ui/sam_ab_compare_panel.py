"""Level-matched A/B comparison for the workbench.

The comparison functions in :mod:`src.audio.sam_workbench.analysis.comparison`
were render-only; this panel is where a listener actually uses them. Two
conditions are rendered off the GUI thread, level-matched with one shared gain
on the second condition, and auditioned through the dialog's single audio
output - never through a second backend.

Comparisons are honest by construction: each condition differs from the other
in exactly one declared thing (the renderer, motion, or interaural modulation),
and the applied gain is reported rather than hidden.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import NDArray

from PyQt5.QtCore import QObject, QThread, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.audio.sam_workbench.analysis.comparison import (
    ComparisonResult,
    _rms,
    render_ab_comparison,
)
from src.audio.sam_workbench.compat import render_sam2_voice

__all__ = ["AbCompareWorker", "SamAbComparePanel"]

#: Renderer-mode pairs compared through :func:`render_ab_comparison`.
MODE_CONDITIONS = {
    "Abstract phase modulation vs HRTF": ("abstract_pm", "hrtf"),
    "Abstract phase modulation vs hybrid": ("abstract_pm", "hybrid"),
    "HRTF vs hybrid (creative cues only)": ("hrtf", "hybrid"),
}

#: Parameter variants compared at fixed renderer mode. The value is how the
#: variant's parameters are derived from the voice's own.
VARIANT_CONDITIONS = {
    "Motion on vs motion off (static direction)": "static_path",
    "Motion vs diotic (both ears identical)": "diotic",
}


def _variant_params(params: Mapping[str, Any], variant: str) -> dict[str, Any]:
    """Derive the comparison condition from the voice's own parameters."""

    modified = dict(params)
    if variant == "static_path":
        # Zero modulation rate freezes the path shape at its origin, leaving
        # one held direction instead of a moving image.
        modified["modFreq"] = 0.0
        for key in ("startModFreq", "endModFreq"):
            modified.pop(key, None)
    elif variant == "diotic":
        # No spatial scale means no interaural difference at all: a control
        # condition every other comparison should beat or lose to honestly.
        modified["spatialScale"] = 0.0
        for key in ("startSpatialScale", "endSpatialScale"):
            modified.pop(key, None)
    return modified


class AbCompareWorker(QObject):
    """Renders both conditions and level-matches the second one."""

    rendered = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        params: Mapping[str, Any],
        sample_rate_hz: int,
        duration_s: float,
        mode_a: str,
        mode_b: str,
    ) -> None:
        super().__init__()
        self._params = copy.deepcopy(dict(params))
        self._sample_rate_hz = int(sample_rate_hz)
        self._duration_s = float(duration_s)
        self._mode_a = str(mode_a)
        self._mode_b = str(mode_b)

    @pyqtSlot()
    def run(self) -> None:
        try:
            result = render_ab_comparison(
                self._params,
                self._duration_s,
                self._sample_rate_hz,
                self._mode_a,
                self._mode_b,
            )
        except Exception as error:  # pragma: no cover - surfaced in the UI
            self.failed.emit(str(error))
            return
        self.rendered.emit(result)


class VariantCompareWorker(QObject):
    """Renders a voice against a derived variant of itself."""

    rendered = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        params: Mapping[str, Any],
        sample_rate_hz: int,
        duration_s: float,
        variant: str,
    ) -> None:
        super().__init__()
        self._params = copy.deepcopy(dict(params))
        self._sample_rate_hz = int(sample_rate_hz)
        self._duration_s = float(duration_s)
        self._variant = str(variant)

    @pyqtSlot()
    def run(self) -> None:
        try:
            reference = copy.deepcopy(self._params)
            variant = _variant_params(reference, self._variant)
            audio_a = render_sam2_voice(self._duration_s, self._sample_rate_hz, params=reference)
            audio_b = render_sam2_voice(self._duration_s, self._sample_rate_hz, params=variant)
            rms_a, rms_b = _rms(audio_a), _rms(audio_b)
            gain_b = rms_a / rms_b if rms_b > 1e-15 else 1.0
            matched_b = np.asarray(audio_b * gain_b, dtype=np.float32)
            result = ComparisonResult(
                mode_a="voice",
                mode_b=self._variant,
                audio_a=audio_a,
                audio_b=matched_b,
                gain_a=1.0,
                gain_b=float(gain_b),
            )
        except Exception as error:  # pragma: no cover - surfaced in the UI
            self.failed.emit(str(error))
            return
        self.rendered.emit(result)


class SamAbComparePanel(QWidget):
    """Render two single-difference conditions and switch between them."""

    #: Emitted as ``(audio_frame_major, sample_rate)`` through the host's one
    #: playback path; this panel never opens its own output device.
    playRequested = pyqtSignal(object, int)
    statusMessage = pyqtSignal(str)

    def __init__(
        self,
        voice_provider: Callable[[], Mapping[str, Any]],
        sample_rate_hz: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._voice_provider = voice_provider
        self._sample_rate_hz = int(sample_rate_hz)
        self._result: ComparisonResult | None = None
        self._thread: QThread | None = None
        self._worker: QObject | None = None

        layout = QVBoxLayout(self)
        group = QGroupBox("A/B compare")
        group.setToolTip(
            "Two renders that differ in exactly one declared thing, "
            "level-matched so loudness cannot masquerade as preference."
        )
        layout.addWidget(group)
        inner = QVBoxLayout(group)

        row = QHBoxLayout()
        row.addWidget(QLabel("Comparison:"))
        self.condition_combo = QComboBox()
        for name in (*MODE_CONDITIONS, *VARIANT_CONDITIONS):
            self.condition_combo.addItem(name)
        self.condition_combo.setAccessibleName("Comparison condition")
        self.condition_combo.setToolTip(
            "Renderer comparisons need the matching assets chosen first; "
            "motion and diotic comparisons work on any abstract voice."
        )
        row.addWidget(self.condition_combo, 1)
        inner.addLayout(row)

        second_row = QHBoxLayout()
        second_row.addWidget(QLabel("Length:"))
        self.duration_seconds = QDoubleSpinBox()
        self.duration_seconds.setRange(0.1, 30.0)
        self.duration_seconds.setValue(1.0)
        self.duration_seconds.setSuffix(" s")
        self.duration_seconds.setAccessibleName("Comparison length in seconds")
        second_row.addWidget(self.duration_seconds)
        self.render_button = QPushButton("Render comparison")
        self.render_button.clicked.connect(self.start_compare)
        self.render_button.setAccessibleName("Render comparison")
        second_row.addWidget(self.render_button)
        self.blind_check = QCheckBox("Blind labels")
        self.blind_check.setToolTip(
            "Shuffle which button plays which condition until you reveal it."
        )
        self.blind_check.setEnabled(False)
        self.blind_check.toggled.connect(self._on_blind_toggled)
        second_row.addWidget(self.blind_check)
        second_row.addStretch(1)
        inner.addLayout(second_row)

        third_row = QHBoxLayout()
        self.play_a_button = QPushButton("Play A")
        self.play_a_button.setEnabled(False)
        self.play_a_button.clicked.connect(lambda: self._play(0))
        self.play_a_button.setAccessibleName("Play condition A")
        third_row.addWidget(self.play_a_button)
        self.play_b_button = QPushButton("Play B")
        self.play_b_button.setEnabled(False)
        self.play_b_button.clicked.connect(lambda: self._play(1))
        self.play_b_button.setAccessibleName("Play condition B")
        third_row.addWidget(self.play_b_button)
        self.reveal_button = QPushButton("Reveal")
        self.reveal_button.setEnabled(False)
        self.reveal_button.clicked.connect(self._reveal)
        self.reveal_button.setAccessibleName("Reveal blind labels")
        third_row.addWidget(self.reveal_button)
        third_row.addStretch(1)
        inner.addLayout(third_row)

        self.result_label = QLabel("No comparison rendered yet.")
        self.result_label.setWordWrap(True)
        self.result_label.setAccessibleName("Comparison result summary")
        inner.addWidget(self.result_label)

    # --- rendering ----------------------------------------------------------

    def start_compare(self) -> None:
        if self._thread is not None:
            self.statusMessage.emit("A comparison render is already running.")
            return
        voice = dict(self._voice_provider())
        params = dict(voice.get("params", {}))
        name = self.condition_combo.currentText()

        worker: QObject
        if name in MODE_CONDITIONS:
            mode_a, mode_b = MODE_CONDITIONS[name]
            params.setdefault("rendererMode", mode_a)
            worker = AbCompareWorker(
                params, self._sample_rate_hz, self.duration_seconds.value(), mode_a, mode_b
            )
        else:
            worker = VariantCompareWorker(
                params, self._sample_rate_hz, self.duration_seconds.value(),
                VARIANT_CONDITIONS[name],
            )

        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.rendered.connect(self._on_rendered)
        worker.failed.connect(self._on_failed)
        worker.rendered.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._worker = worker
        self._thread = thread
        self.render_button.setEnabled(False)
        self.statusMessage.emit("Rendering comparison…")
        thread.start()

    @pyqtSlot(object)
    def _on_rendered(self, result: ComparisonResult) -> None:
        self._result = result
        gain_text = "" if result.gain_b == 1.0 else f" (B level-matched ×{result.gain_b:.3f})"
        self.result_label.setText(
            f"A = {result.mode_a}, B = {result.mode_b}{gain_text}. "
            "Use Play A / Play B to switch."
        )
        self.play_a_button.setEnabled(True)
        self.play_b_button.setEnabled(True)
        self.blind_check.setEnabled(True)
        if self.blind_check.isChecked():
            self._apply_blind_labels()
        self.statusMessage.emit("Comparison ready.")

    @pyqtSlot(str)
    def _on_failed(self, message: str) -> None:
        self.result_label.setText(f"Comparison failed: {message}")
        self.statusMessage.emit(f"Comparison failed: {message}")

    @pyqtSlot()
    def _on_thread_finished(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = None
        self._worker = None
        self.render_button.setEnabled(True)

    # --- playback -----------------------------------------------------------

    def _play(self, index: int) -> None:
        if self._result is None:
            return
        audio = self._result.audio_a if index == 0 else self._result.audio_b
        self.playRequested.emit(np.asarray(audio, dtype=np.float32), int(self._sample_rate_hz))

    # --- blind labels -------------------------------------------------------

    def _on_blind_toggled(self, checked: bool) -> None:
        if self._result is None:
            return
        if checked:
            self._apply_blind_labels()
        else:
            self.play_a_button.setText("Play A")
            self.play_b_button.setText("Play B")
            self.reveal_button.setEnabled(False)

    def _apply_blind_labels(self) -> None:
        # One swap bit per result keeps the mapping stable while listening but
        # unpredictable before the reveal.
        swapped = bool(int(np.random.default_rng().integers(0, 2)))
        self._blind_swapped = swapped
        self.play_a_button.setText("Play X" if not swapped else "Play Y")
        self.play_b_button.setText("Play Y" if not swapped else "Play X")
        self.reveal_button.setEnabled(True)
        self.result_label.setText(
            f"A = {self._result.mode_a}, B = {self._result.mode_b} — labels hidden."
        )

    def _reveal(self) -> None:
        if self._result is None:
            return
        swapped = getattr(self, "_blind_swapped", False)
        left = self._result.mode_b if swapped else self._result.mode_a
        right = self._result.mode_a if swapped else self._result.mode_b
        self.play_a_button.setText(f"Play A ({left})")
        self.play_b_button.setText(f"Play B ({right})")
        self.reveal_button.setEnabled(False)
        self.statusMessage.emit(f"Revealed: X was {left}, Y was {right}.")

    # --- lifecycle ----------------------------------------------------------

    def shutdown(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
