"""Studio-grade interactive UI widgets for BinauralBuilder."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QTreeView,
    QVBoxLayout,
    QWidget,
)


VOICE_LINE_COLORS: Tuple[str, ...] = (
    "#2DD4BF",  # Primary Cyan
    "#60A5FA",  # Sky Blue
    "#F59E0B",  # Amber
    "#A78BFA",  # Violet
    "#F472B6",  # Pink
    "#34D399",  # Emerald
    "#FB7185",  # Coral
    "#38BDF8",  # Light Cyan
)

METRIC_BEAT = "beat"
METRIC_CARRIER = "carrier"
METRIC_VOLUME = "volume"


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes}:{secs:02d}"


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or isinstance(val, bool):
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _extract_pair_from_keys(
    params: Dict[str, Any],
    keys: Sequence[str],
    is_transition: bool,
    preferred_bases: Sequence[str] = (),
) -> Tuple[Optional[float], Optional[float]]:
    """Extract (start_val, end_val) from candidate parameter keys."""
    if not keys:
        return None, None

    start_keys = [k for k in keys if k.lower().startswith("start")]
    end_keys = [k for k in keys if k.lower().startswith("end")]
    normal_keys = [
        k for k in keys if not k.lower().startswith(("start", "end", "target"))
    ]

    if is_transition:
        # Prefer matching start/end pairs matching preferred_bases first
        for base_pref in preferred_bases:
            pref_low = base_pref.lower()
            for sk in start_keys:
                base = sk[5:]
                if base.lower() == pref_low:
                    ek = "end" + base
                    s_val = _safe_float(params.get(sk))
                    e_val = _safe_float(params.get(ek)) if ek in params else s_val
                    if s_val is not None:
                        return s_val, (e_val if e_val is not None else s_val)
        for sk in start_keys:
            base = sk[5:]
            ek = "end" + base
            if ek in params:
                s_val = _safe_float(params.get(sk))
                e_val = _safe_float(params.get(ek))
                if s_val is not None or e_val is not None:
                    return (
                        s_val if s_val is not None else e_val,
                        e_val if e_val is not None else s_val,
                    )
        if start_keys:
            s_val = _safe_float(params.get(start_keys[0]))
            if s_val is not None:
                return s_val, s_val
        if end_keys:
            e_val = _safe_float(params.get(end_keys[0]))
            if e_val is not None:
                return e_val, e_val

    for pref in preferred_bases:
        for nk in normal_keys:
            if nk.lower() == pref.lower():
                val = _safe_float(params.get(nk))
                if val is not None:
                    return val, val
    for nk in normal_keys:
        val = _safe_float(params.get(nk))
        if val is not None:
            return val, val
    return None, None


def _extract_voice_beat(voice: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    params = voice.get("params", {}) or {}
    is_trans = bool(voice.get("is_transition", False))
    beat_keys = [k for k in params if "beat" in k.lower() and "freq" in k.lower()]
    if not beat_keys:
        beat_keys = [k for k in params if "modfreq" in k.lower()]
    s_val, e_val = _extract_pair_from_keys(
        params, beat_keys, is_trans, preferred_bases=("beatFreq", "modFreq")
    )
    if s_val is None or e_val is None:
        return None, None
    return abs(s_val), abs(e_val)


def _extract_voice_carrier(voice: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    params = voice.get("params", {}) or {}
    is_trans = bool(voice.get("is_transition", False))
    exclude_tokens = ("beat", "osc", "lfo", "mod", "flange", "notch", "sweep", "cutoff")
    freq_keys = [
        k
        for k in params
        if ("freq" in k.lower() or "frequency" in k.lower())
        and not any(tok in k.lower() for tok in exclude_tokens)
    ]
    s_val, e_val = _extract_pair_from_keys(
        params,
        freq_keys,
        is_trans,
        preferred_bases=("baseFreq", "carrierFreq", "frequency"),
    )
    if s_val is None or e_val is None:
        return None, None
    return abs(s_val), abs(e_val)


def _extract_voice_rl_volumes(
    voice: Dict[str, Any],
) -> Tuple[Tuple[Optional[float], Optional[float]], Tuple[Optional[float], Optional[float]]]:
    """Return ((start_L, end_L), (start_R, end_R)) linear amplitudes for a voice."""
    params = voice.get("params", {}) or {}
    is_trans = bool(voice.get("is_transition", False))

    amp_keys = [
        k
        for k in params
        if "amp" in k.lower() and "osc" not in k.lower() and "mod" not in k.lower()
    ]
    left_keys = [k for k in amp_keys if k.endswith("L") or k.lower().endswith("_l") or "left" in k.lower()]
    right_keys = [k for k in amp_keys if k.endswith("R") or k.lower().endswith("_r") or "right" in k.lower()]
    mono_keys = [k for k in amp_keys if k not in left_keys and k not in right_keys]

    l_pair = _extract_pair_from_keys(params, left_keys, is_trans, preferred_bases=("ampL",))
    r_pair = _extract_pair_from_keys(params, right_keys, is_trans, preferred_bases=("ampR",))

    if l_pair == (None, None) and r_pair == (None, None):
        m_pair = _extract_pair_from_keys(params, mono_keys, is_trans, preferred_bases=("amp", "amplitude"))
        if m_pair != (None, None):
            l_pair = m_pair
            r_pair = m_pair

    return l_pair, r_pair


def _voice_track_identity(voice: Dict[str, Any], idx: int, seen_in_step: Dict[str, int]) -> Tuple[str, str]:
    """Return a stable (series_key, display_label) for a voice within a step."""
    desc = str(voice.get("description", "") or "").strip()
    func = str(voice.get("synth_function_name", "") or "").strip()
    if desc:
        base_label = desc
    elif func:
        short_fn = func.replace("_transition", "").replace("_", " ").strip()
        base_label = f"V{idx + 1} ({short_fn})"
    else:
        base_label = f"Voice {idx + 1}"

    count = seen_in_step.get(base_label, 0)
    seen_in_step[base_label] = count + 1
    if count > 0:
        label = f"{base_label} #{count + 1}"
    else:
        label = base_label
    return label, label


def _build_voice_series(
    steps: Sequence[Dict[str, Any]],
    metric_mode: str,
) -> List[Dict[str, Any]]:
    """Build independent per-voice line series across all steps.

    Each returned series dict has:
      - ``key``: unique identifier
      - ``label``: display name for legend
      - ``color``: hex color string
      - ``dashed``: bool (True for right-channel lines in volume mode)
      - ``channel``: Optional[str] ('L', 'R', or None)
      - ``segments``: list of (step_index, start_val, end_val, init_offset, trans_dur)
    """
    voice_order: List[str] = []
    voice_colors: Dict[str, str] = {}
    series_map: Dict[str, Dict[str, Any]] = {}

    def _get_voice_color(v_key: str) -> str:
        if v_key not in voice_colors:
            voice_colors[v_key] = VOICE_LINE_COLORS[len(voice_order) % len(VOICE_LINE_COLORS)]
            voice_order.append(v_key)
        return voice_colors[v_key]

    def _add_segment(
        s_key: str,
        label: str,
        color: str,
        dashed: bool,
        channel: Optional[str],
        step_idx: int,
        s_val: float,
        e_val: float,
        init_off: float,
        trans_dur: float,
    ) -> None:
        if s_key not in series_map:
            series_map[s_key] = {
                "key": s_key,
                "label": label,
                "color": color,
                "dashed": dashed,
                "channel": channel,
                "segments": [],
            }
        series_map[s_key]["segments"].append(
            (step_idx, s_val, e_val, init_off, trans_dur)
        )

    for step_idx, step in enumerate(steps):
        voices = step.get("voices", []) or []
        seen_in_step: Dict[str, int] = {}
        for v_idx, voice in enumerate(voices):
            v_key, v_label = _voice_track_identity(voice, v_idx, seen_in_step)
            params = voice.get("params", {}) or {}
            is_trans = bool(voice.get("is_transition", False))
            init_off = (_safe_float(params.get("initial_offset")) or 0.0) if is_trans else 0.0
            trans_dur = (
                (_safe_float(params.get("duration", params.get("post_offset"))) or 0.0)
                if is_trans
                else 0.0
            )

            if metric_mode == METRIC_BEAT:
                s_val, e_val = _extract_voice_beat(voice)
                if s_val is not None and e_val is not None:
                    color = _get_voice_color(v_key)
                    _add_segment(
                        v_key, v_label, color, False, None,
                        step_idx, s_val, e_val, init_off, trans_dur,
                    )
            elif metric_mode == METRIC_CARRIER:
                s_val, e_val = _extract_voice_carrier(voice)
                if s_val is not None and e_val is not None:
                    color = _get_voice_color(v_key)
                    _add_segment(
                        v_key, v_label, color, False, None,
                        step_idx, s_val, e_val, init_off, trans_dur,
                    )
            elif metric_mode == METRIC_VOLUME:
                (sl, el), (sr, er) = _extract_voice_rl_volumes(voice)
                if sl is not None and el is not None:
                    color = _get_voice_color(v_key)
                    _add_segment(
                        f"{v_key}::L", f"{v_label} (L)", color, False, "L",
                        step_idx, sl, el, init_off, trans_dur,
                    )
                if sr is not None and er is not None:
                    color = _get_voice_color(v_key)
                    _add_segment(
                        f"{v_key}::R", f"{v_label} (R)", color, True, "R",
                        step_idx, sr, er, init_off, trans_dur,
                    )

    return list(series_map.values())


class DraggableStepList(QListWidget):
    """QListWidget supporting internal drag-and-drop step reordering."""

    stepsReordered = pyqtSignal(int, int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self._drag_start_row: int = -1

    def startDrag(self, supportedActions):
        self._drag_start_row = self.currentRow()
        super().startDrag(supportedActions)

    def dropEvent(self, event):
        from_row = self._drag_start_row
        super().dropEvent(event)
        to_row = self.currentRow()
        if from_row >= 0 and to_row >= 0 and from_row != to_row:
            self.stepsReordered.emit(from_row, to_row)
        self._drag_start_row = -1


class DraggableStepTreeView(QTreeView):
    """QTreeView with drag-and-drop row reordering for StepModel."""

    stepReordered = pyqtSignal(int, int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self._drag_source_row: int = -1

    def mousePressEvent(self, event):
        idx = self.indexAt(event.pos())
        self._drag_source_row = idx.row() if idx.isValid() else -1
        super().mousePressEvent(event)

    def dragEnterEvent(self, event):
        if event.source() is self:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.source() is self:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        if event.source() is not self or self._drag_source_row < 0:
            event.ignore()
            return
        model = self.model()
        if model is None or model.rowCount() <= 1:
            event.ignore()
            return
        target_idx = self.indexAt(event.pos())
        if target_idx.isValid():
            target_row = target_idx.row()
        else:
            target_row = model.rowCount() - 1
        source_row = self._drag_source_row
        self._drag_source_row = -1
        event.acceptProposedAction()
        if source_row != target_row:
            self.stepReordered.emit(source_row, target_row)


class EntrainmentTimelineCanvas(QWidget):
    """Interactive QPainter canvas showing per-voice curves across steps."""

    stepClicked = pyqtSignal(int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._steps: List[Dict[str, Any]] = []
        self._selected_step: Optional[int] = None
        self._hover_step: Optional[int] = None
        self._metric_mode: str = METRIC_BEAT
        self._step_rects: List[QRectF] = []
        self._last_series: List[Dict[str, Any]] = []
        self.setMinimumHeight(145)
        self.setMaximumHeight(240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)

    @property
    def metric_mode(self) -> str:
        return self._metric_mode

    def set_metric_mode(self, mode: str) -> None:
        if mode not in (METRIC_BEAT, METRIC_CARRIER, METRIC_VOLUME):
            return
        if self._metric_mode != mode:
            self._metric_mode = mode
            self.update()

    def set_steps(
        self,
        steps: Sequence[Dict[str, Any]],
        selected_step: Optional[int] = None,
    ) -> None:
        self._steps = list(steps or [])
        self._selected_step = selected_step
        self.update()

    def set_selected_step(self, selected_step: Optional[int]) -> None:
        if self._selected_step != selected_step:
            self._selected_step = selected_step
            self.update()

    def _hit_test(self, x: float) -> Optional[int]:
        for idx, rect in enumerate(self._step_rects):
            if rect.left() <= x <= rect.right():
                return idx
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            hit = self._hit_test(float(event.pos().x()))
            if hit is not None:
                self._selected_step = hit
                self.update()
                self.stepClicked.emit(hit)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        hit = self._hit_test(float(event.pos().x()))
        if hit != self._hover_step:
            self._hover_step = hit
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        if self._hover_step is not None:
            self._hover_step = None
            self.update()
        super().leaveEvent(event)

    def _format_axis_val(self, val: float) -> str:
        if self._metric_mode == METRIC_VOLUME:
            return f"{val:.2f}"
        if val >= 100.0:
            return f"{val:.0f}Hz"
        return f"{val:.1f}Hz"

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        header_h = 26.0
        legend_h = 20.0
        axis_w = 50.0
        pad_right = 10.0
        plot_left = axis_w
        plot_top = header_h + 2.0
        plot_h = max(24.0, h - plot_top - legend_h - 4.0)
        plot_w = max(20.0, w - plot_left - pad_right)

        # Background
        painter.fillRect(QRectF(0, 0, w, h), QColor("#15181C"))
        plot_rect = QRectF(plot_left, plot_top, plot_w, plot_h)
        painter.fillRect(plot_rect, QColor("#1B1F24"))

        self._step_rects = []
        self._last_series = []
        if not self._steps:
            painter.setPen(QColor("#8B949E"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(
                plot_rect,
                Qt.AlignCenter,
                "Add steps with voices to visualize the timeline",
            )
            return

        durations = []
        for s in self._steps:
            try:
                d = float(s.get("duration", 0.0))
            except (TypeError, ValueError):
                d = 0.0
            durations.append(max(d, 1.0))
        total_dur = sum(durations)
        if total_dur <= 0:
            total_dur = float(len(self._steps))

        # Compute step x spans
        x_cursor = plot_left
        step_spans: List[Tuple[float, float, float]] = []
        for i, dur in enumerate(durations):
            seg_w = (dur / total_dur) * plot_w
            x0 = x_cursor
            x1 = x_cursor + seg_w
            x_cursor = x1
            self._step_rects.append(QRectF(x0, 0.0, seg_w, h))
            step_spans.append((x0, x1, dur))

        # Subtle horizontal grid lines
        grid_pen = QPen(QColor(255, 255, 255, 22), 1.0)
        painter.setPen(grid_pen)
        for frac in (0.25, 0.5, 0.75):
            gy = plot_top + plot_h * frac
            painter.drawLine(QPointF(plot_left, gy), QPointF(plot_left + plot_w, gy))

        # Draw step headers, selection shading, and vertical dividers
        header_font = QFont("Segoe UI", 8)
        for i, (x0, x1, _dur) in enumerate(step_spans):
            seg_w = x1 - x0
            is_sel = i == self._selected_step
            is_hov = i == self._hover_step

            if is_sel:
                painter.fillRect(
                    QRectF(x0, plot_top, seg_w, plot_h),
                    QColor(45, 212, 191, 20),
                )
            elif is_hov:
                painter.fillRect(
                    QRectF(x0, plot_top, seg_w, plot_h),
                    QColor(255, 255, 255, 10),
                )

            if i > 0:
                painter.setPen(QPen(QColor("#2A3038"), 1.0))
                painter.drawLine(QPointF(x0, 2.0), QPointF(x0, plot_top + plot_h))

            hdr_rect = QRectF(x0, 2.0, seg_w, header_h - 2.0)
            hdr_bg = QColor("#222B30") if is_sel else QColor("#181C21")
            painter.fillRect(hdr_rect, hdr_bg)
            if is_sel:
                painter.setPen(QPen(QColor("#2DD4BF"), 1.5))
                painter.drawRect(hdr_rect.adjusted(0.5, 0.5, -0.5, -0.5))
            else:
                painter.setPen(QPen(QColor("#2A3038"), 1.0))
                painter.drawRect(hdr_rect.adjusted(0.5, 0.5, -0.5, -0.5))

            desc = str(self._steps[i].get("description", "") or f"Step {i + 1}").strip()
            dur_str = _format_mmss(float(self._steps[i].get("duration", 0.0) or 0.0))
            label = (
                f"Step {i + 1}: {desc} ({dur_str})"
                if desc != f"Step {i + 1}"
                else f"Step {i + 1} ({dur_str})"
            )
            header_font.setBold(is_sel)
            painter.setFont(header_font)
            painter.setPen(QColor("#FFFFFF") if is_sel else QColor("#9DA7B3"))
            elided = painter.fontMetrics().elidedText(
                label, Qt.ElideRight, max(10, int(seg_w - 10))
            )
            painter.drawText(
                hdr_rect.adjusted(6, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft, elided
            )

        # Build independent per-voice series for the selected metric mode
        series_list = _build_voice_series(self._steps, self._metric_mode)
        self._last_series = series_list

        all_vals: List[float] = []
        for s in series_list:
            for _step_idx, s_val, e_val, _io, _td in s["segments"]:
                all_vals.append(s_val)
                all_vals.append(e_val)

        if all_vals:
            v_min = min(all_vals)
            v_max = max(all_vals)
            if self._metric_mode == METRIC_VOLUME:
                y_lo = min(0.0, v_min)
                y_hi = max(1.0, v_max * 1.1)
            else:
                span = max(v_max - v_min, 2.0 if self._metric_mode == METRIC_BEAT else 20.0)
                y_lo = max(0.0, v_min - span * 0.2)
                y_hi = v_max + span * 0.2

            def _val_to_y(val: float) -> float:
                norm = (val - y_lo) / max(1e-6, (y_hi - y_lo))
                return plot_top + plot_h - 8.0 - norm * max(10.0, plot_h - 16.0)

            # Y-axis labels (top, mid, bottom)
            axis_font = QFont("JetBrains Mono", 7)
            painter.setFont(axis_font)
            painter.setPen(QColor("#8B949E"))
            for val in (y_hi, (y_lo + y_hi) * 0.5, y_lo):
                yy = _val_to_y(val)
                painter.drawText(
                    QRectF(2.0, yy - 7.0, axis_w - 6.0, 14.0),
                    Qt.AlignRight | Qt.AlignVCenter,
                    self._format_axis_val(val),
                )

            # Draw each voice's independent line
            for s_idx, series in enumerate(series_list):
                color = QColor(series["color"])
                dashed = bool(series["dashed"])
                segs = sorted(series["segments"], key=lambda item: item[0])

                # Group consecutive step indices into contiguous polylines
                runs: List[List[Tuple[int, float, float, float, float]]] = []
                for seg in segs:
                    if not runs or seg[0] != runs[-1][-1][0] + 1:
                        runs.append([seg])
                    else:
                        runs[-1].append(seg)

                for run in runs:
                    curve_path = QPainterPath()
                    fill_path = QPainterPath()
                    started = False
                    last_pt: Optional[QPointF] = None

                    for step_idx, s_val, e_val, init_off, trans_dur in run:
                        x0, x1, step_dur = step_spans[step_idx]
                        y0 = _val_to_y(s_val)
                        y1 = _val_to_y(e_val)
                        p0 = QPointF(x0, y0)
                        p1 = QPointF(x1, y1)

                        if not started:
                            curve_path.moveTo(p0)
                            fill_path.moveTo(QPointF(x0, plot_top + plot_h))
                            fill_path.lineTo(p0)
                            started = True
                        else:
                            curve_path.lineTo(p0)
                            fill_path.lineTo(p0)

                        if abs(e_val - s_val) > 1e-5:
                            # Respect initial_offset / transition duration when set
                            seg_w = x1 - x0
                            t0_frac = min(0.95, max(0.0, init_off / max(step_dur, 1e-6))) if init_off > 0 else 0.0
                            if trans_dur > 0:
                                t1_frac = min(1.0, t0_frac + trans_dur / max(step_dur, 1e-6))
                            else:
                                t1_frac = 1.0
                            tx0 = x0 + t0_frac * seg_w
                            tx1 = x0 + max(t0_frac, t1_frac) * seg_w

                            if tx0 > x0 + 0.5:
                                curve_path.lineTo(QPointF(tx0, y0))
                                fill_path.lineTo(QPointF(tx0, y0))
                            mid_x = (tx0 + tx1) * 0.5
                            c1 = QPointF(mid_x, y0)
                            c2 = QPointF(mid_x, y1)
                            ramp_end = QPointF(tx1, y1)
                            curve_path.cubicTo(c1, c2, ramp_end)
                            fill_path.cubicTo(c1, c2, ramp_end)
                            if tx1 < x1 - 0.5:
                                curve_path.lineTo(p1)
                                fill_path.lineTo(p1)
                        else:
                            curve_path.lineTo(p1)
                            fill_path.lineTo(p1)
                        last_pt = p1

                    if started and last_pt is not None:
                        # Subtle translucent fill under primary solid curves
                        if not dashed and s_idx < 3:
                            fill_path.lineTo(QPointF(last_pt.x(), plot_top + plot_h))
                            fill_path.closeSubpath()
                            grad = QLinearGradient(0, plot_top, 0, plot_top + plot_h)
                            c_top = QColor(color)
                            c_top.setAlpha(45 if s_idx == 0 else 22)
                            c_bot = QColor(color)
                            c_bot.setAlpha(4)
                            grad.setColorAt(0.0, c_top)
                            grad.setColorAt(1.0, c_bot)
                            painter.fillPath(fill_path, QBrush(grad))

                        # Soft glow for solid curves
                        if not dashed:
                            glow = QColor(color)
                            glow.setAlpha(55)
                            painter.setPen(QPen(glow, 4.5, Qt.SolidLine, Qt.RoundCap))
                            painter.drawPath(curve_path)

                        pen_style = Qt.DashLine if dashed else Qt.SolidLine
                        pen = QPen(color, 2.0, pen_style, Qt.RoundCap)
                        if dashed:
                            pen.setDashPattern([4.0, 3.0])
                        painter.setPen(pen)
                        painter.drawPath(curve_path)

            # Compact Legend Strip at bottom
            legend_y = plot_top + plot_h + 3.0
            legend_font = QFont("Segoe UI", 8)
            painter.setFont(legend_font)
            fm = painter.fontMetrics()
            lx = plot_left + 4.0
            max_lx = plot_left + plot_w - 8.0

            # In R/L volume mode, show one color swatch per voice + L/R style hint
            if self._metric_mode == METRIC_VOLUME:
                seen_voices: List[Tuple[str, str]] = []
                seen_keys = set()
                for s in series_list:
                    base_name = s["key"].rsplit("::", 1)[0]
                    if base_name not in seen_keys:
                        seen_keys.add(base_name)
                        seen_voices.append((base_name, s["color"]))
                # Style key on right
                style_hint = "— L   --- R"
                hint_w = fm.horizontalAdvance(style_hint) + 6
                painter.setPen(QColor("#9DA7B3"))
                painter.drawText(
                    QRectF(max_lx - hint_w, legend_y, hint_w, legend_h - 2.0),
                    Qt.AlignRight | Qt.AlignVCenter,
                    style_hint,
                )
                max_lx -= hint_w + 8.0
                legend_items = seen_voices
            else:
                legend_items = [(s["label"], s["color"]) for s in series_list]

            for label_txt, col_hex in legend_items:
                item_w = 14.0 + fm.horizontalAdvance(label_txt) + 12.0
                if lx + 30.0 > max_lx:
                    break
                painter.setPen(QPen(QColor(col_hex), 2.5, Qt.SolidLine, Qt.RoundCap))
                mid_y = legend_y + (legend_h - 2.0) * 0.5
                painter.drawLine(QPointF(lx, mid_y), QPointF(lx + 10.0, mid_y))
                painter.setPen(QColor("#C9D1D9"))
                avail = max(16, int(max_lx - (lx + 14.0)))
                elided_lbl = fm.elidedText(label_txt, Qt.ElideRight, avail)
                painter.drawText(
                    QRectF(lx + 14.0, legend_y, avail, legend_h - 2.0),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    elided_lbl,
                )
                lx += item_w
        else:
            painter.setPen(QColor("#8B949E"))
            painter.setFont(QFont("Segoe UI", 9))
            mode_names = {
                METRIC_BEAT: "beat frequency",
                METRIC_CARRIER: "carrier frequency",
                METRIC_VOLUME: "R/L volume",
            }
            painter.drawText(
                plot_rect,
                Qt.AlignCenter,
                f"No {mode_names.get(self._metric_mode, 'voice')} data in current steps",
            )

        # Outer border
        painter.setPen(QPen(QColor("#2A3038"), 1.0))
        painter.drawRect(plot_rect.adjusted(0.5, 0.5, -0.5, -0.5))


class TimelineSection(QFrame):
    """Collapsible Entrainment Timeline panel with per-voice curves & metric toggles."""

    stepSelected = pyqtSignal(int)
    metricModeChanged = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("studioCard")
        self._expanded = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        self._title_label = QLabel("▾  Entrainment Timeline")
        self._title_label.setObjectName("sectionTitle")
        header_row.addWidget(self._title_label)

        header_row.addSpacing(8)

        # Metric mode segmented toggle buttons
        self._metric_group = QButtonGroup(self)
        self._metric_group.setExclusive(True)

        self.beat_mode_btn = QToolButton()
        self.beat_mode_btn.setText("Beat Freq")
        self.beat_mode_btn.setCheckable(True)
        self.beat_mode_btn.setChecked(True)
        self.beat_mode_btn.setToolTip("Plot each voice's beat frequency (Hz) over time")

        self.carrier_mode_btn = QToolButton()
        self.carrier_mode_btn.setText("Carrier Freq")
        self.carrier_mode_btn.setCheckable(True)
        self.carrier_mode_btn.setToolTip("Plot each voice's carrier / base frequency (Hz) over time")

        self.volume_mode_btn = QToolButton()
        self.volume_mode_btn.setText("R/L Volume")
        self.volume_mode_btn.setCheckable(True)
        self.volume_mode_btn.setToolTip("Plot each voice's Left (solid) and Right (dashed) amplitude over time")

        self._metric_buttons = {
            METRIC_BEAT: self.beat_mode_btn,
            METRIC_CARRIER: self.carrier_mode_btn,
            METRIC_VOLUME: self.volume_mode_btn,
        }
        for mode_key, btn in self._metric_buttons.items():
            self._metric_group.addButton(btn)
            btn.clicked.connect(lambda _checked=False, m=mode_key: self.set_metric_mode(m))
            header_row.addWidget(btn)

        header_row.addStretch(1)

        self.toggle_button = QPushButton("Hide Timeline ▲")
        self.toggle_button.setObjectName("toolAction")
        self.toggle_button.clicked.connect(self.toggle_expanded)
        header_row.addWidget(self.toggle_button)
        layout.addLayout(header_row)

        self.canvas = EntrainmentTimelineCanvas(self)
        self.canvas.stepClicked.connect(self.stepSelected.emit)
        layout.addWidget(self.canvas)

    def metric_mode(self) -> str:
        return self.canvas.metric_mode

    def set_metric_mode(self, mode: str) -> None:
        if mode not in self._metric_buttons:
            return
        btn = self._metric_buttons[mode]
        if not btn.isChecked():
            btn.setChecked(True)
        if self.canvas.metric_mode != mode:
            self.canvas.set_metric_mode(mode)
            self.metricModeChanged.emit(mode)

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.canvas.setVisible(self._expanded)
        if self._expanded:
            self._title_label.setText("▾  Entrainment Timeline")
            self.toggle_button.setText("Hide Timeline ▲")
        else:
            self._title_label.setText("▸  Entrainment Timeline")
            self.toggle_button.setText("Show Timeline ▼")

    def update_timeline(
        self,
        steps: Sequence[Dict[str, Any]],
        selected_step: Optional[int] = None,
    ) -> None:
        self.canvas.set_steps(steps, selected_step)

    def set_selected_step(self, selected_step: Optional[int]) -> None:
        self.canvas.set_selected_step(selected_step)
