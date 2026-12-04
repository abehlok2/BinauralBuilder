import sys
import json
from src.synth_functions import sound_creator  # Updated import path
import soundfile as sf
import os
import copy  # For deep copying voice data
import traceback  # For error reporting
import tempfile
from pathlib import Path
from collections import OrderedDict

from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QLabel,
    QLineEdit,
    QCheckBox,
    QComboBox,
    QSpinBox,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QTextEdit,
    QGroupBox,
    QSplitter,
    QFileDialog,
    QMessageBox,
    QDialog,
    QSizePolicy,
    QInputDialog,
    QHeaderView,
    QSlider,
    QDoubleSpinBox,
    QAbstractItemView,
    QAction,
    QProgressBar,
    QStyle,
    QFrame,
    QTabWidget,
    QScrollArea,
    QMenu,
    QToolButton,
)

from PyQt5.QtCore import Qt, pyqtSlot, QTimer, QBuffer, QIODevice, QItemSelectionModel

from PyQt5.QtGui import QIntValidator, QDoubleValidator, QFont
try:
    from PyQt5.QtMultimedia import (
        QAudioFormat,
        QAudioOutput,
        QAudioDeviceInfo,
        QAudio,
    )
except Exception as e:  # noqa: PIE786 - generic Exception to capture missing Qt deps
    print(
        "ERROR: Failed to import PyQt5.QtMultimedia modules.\n"\
        "Ensure PyQt5 with multimedia extras is installed and system libraries are available.\n"\
        f"Original error: {e}"
    )
    QAudioFormat = QAudioOutput = QAudioDeviceInfo = QAudio = None

from functools import partial
from src.ui.themes import THEMES, apply_theme
from src.utils.preferences import Preferences
from src.utils.settings_file import load_settings, save_settings
from src.ui.preferences_dialog import PreferencesDialog
from src.ui.noise_generator_dialog import NoiseGeneratorDialog
from src.ui.frequency_tester_dialog import FrequencyTesterDialog
from src.ui.subliminal_dialog import SubliminalDialog
from src.utils.timeline_visualizer import visualize_track_timeline
from src.ui.overlay_clip_dialog import OverlayClipDialog
from src.ui.collapsible_box import CollapsibleBox
from src.ui.studio_widgets import DraggableStepTreeView, TimelineSection
from src.audio.sam_workbench.recovery import DEFAULT_AUTOSAVE_SECONDS, RecoveryStore


def _recovery_fallback_directory() -> Path:
    """Where a never-saved track's snapshot goes.

    Beside the project when there is one; in the application's own data folder
    otherwise, so unsaved work still survives a crash.
    """

    try:
        from PyQt5.QtCore import QStandardPaths

        root = QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
        if root:
            directory = Path(root) / "recovery"
            directory.mkdir(parents=True, exist_ok=True)
            return directory
    except Exception:  # pragma: no cover - headless or restricted install
        pass
    return Path(tempfile.gettempdir())
from src.ui.binaural_encoder_dialog import BinauralEncoderDialog
from src.models import StepModel, VoiceModel
from src.utils.voice_file import (
    VoicePreset,
    save_voice_preset_list,
    load_voice_preset_list,
    VOICES_FILE_EXTENSION,
)
from src.ui.html_delegate import HTMLDelegate

# Disable Windows action sounds by overriding QMessageBox helpers
def _silent_message_box(parent, title, text, buttons=QMessageBox.Ok, default_button=QMessageBox.NoButton):
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setText(text)
    box.setStandardButtons(buttons)
    box.setDefaultButton(default_button)
    box.setIcon(QMessageBox.NoIcon)
    return box.exec_()


def _patch_qmessagebox():
    """Replace QMessageBox helpers to prevent system notification sounds."""

    def _wrap(default_buttons):
        def wrapper(parent, title, text, buttons=default_buttons, default_button=QMessageBox.NoButton):
            return _silent_message_box(parent, title, text, buttons, default_button)

        return wrapper

    QMessageBox.information = _wrap(QMessageBox.Ok)
    QMessageBox.warning = _wrap(QMessageBox.Ok)
    QMessageBox.critical = _wrap(QMessageBox.Ok)

    def question_wrapper(
        parent,
        title,
        text,
        buttons=QMessageBox.StandardButtons(QMessageBox.Yes | QMessageBox.No),
        default_button=QMessageBox.NoButton,
    ):
        return _silent_message_box(parent, title, text, buttons, default_button)

    QMessageBox.question = question_wrapper


_patch_qmessagebox()

# Attempt to import VoiceEditorDialog. Handle if ui/voice_editor_dialog.py is not found.
try:
    from src.ui.voice_editor_dialog import VoiceEditorDialog, get_default_params_for_function
    from src.ui.voice_detail_display_dialog import get_default_display_flag
    VOICE_EDITOR_DIALOG_AVAILABLE = True
except ImportError:
    VOICE_EDITOR_DIALOG_AVAILABLE = False

    def get_default_params_for_function(func_name_from_combo: str, is_transition_mode: bool):
        return OrderedDict()

    def get_default_display_flag(param_name: str) -> bool:
        return True

    # Create a dummy VoiceEditorDialog if the real one is not available
    # This allows the main application to run, but voice editing will be non-functional.
    class VoiceEditorDialog(QDialog):
        def __init__(self, parent=None, app_ref=None, step_index=None, voice_index=None, voice_data_override=None):
            super().__init__(parent)
            self.setWindowTitle("Voice Editor (Unavailable)")
            layout = QVBoxLayout(self)
            label = QLabel("VoiceEditorDialog is not available. Please ensure 'ui/voice_editor_dialog.py' exists.")
            layout.addWidget(label)
            ok_button = QPushButton("OK")
            ok_button.clicked.connect(self.reject)
            layout.addWidget(ok_button)
            print("WARNING: ui.voice_editor_dialog.VoiceEditorDialog not found. Voice editing will be limited/non-functional.")

        def exec_(self):
            # Override exec_ to prevent showing a non-functional dialog,
            # or show a simple message.
            QMessageBox.critical(self.parent(), "Voice Editor Error", "VoiceEditorDialog component is missing.\nCannot add or edit voices.")
            return QDialog.Rejected


# Numpy is used in _generate_test_step_audio
import numpy as np

# Common stylesheet for a slightly more modern dark look
GLOBAL_STYLE_SHEET = """
QWidget {
    font-size: 10pt;
}
QGroupBox {
    border: 1px solid #444444;
    border-radius: 4px;
    margin-top: 8px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 3px 0 3px;
}
QPushButton {
    padding: 4px 12px;
}
QTreeWidget {
    background-color: #2b2b2b;

    color: #ffffff;

}
QLineEdit, QComboBox, QSlider {
    background-color: #202020;
    border: 1px solid #555555;
    color: #ffffff;
}
"""

# Material global style with subtle shadows and rounded cards
GLOBAL_STYLE_SHEET_MATERIAL = """
QWidget {
    font-size: 10pt;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #d0d0d0;
    border-radius: 8px;
    margin-top: 12px;
    padding: 8px;

}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 4px;
}
QPushButton {
    padding: 6px 16px;
    border-radius: 4px;
}
QLineEdit, QComboBox, QSlider {
    background-color: #ffffff;
    border: 1px solid #bdbdbd;
    color: #212121;
    border-radius: 4px;
    padding: 2px 4px;
}
"""

# --- Constants ---
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_CROSSFADE = 1.0 # Ensure float for consistency
DEFAULT_CROSSFADE_OVERLAP = 1.0
DEFAULT_CONTINUITY_MAX_DB_STEP = 1.0
DEFAULT_CONTINUITY_WINDOW_MS = 75
MAX_VOICES_PER_STEP = 100 # From previous version
ENVELOPE_TYPE_NONE = "None" # From previous, useful if VoiceEditorDialog uses it
ENVELOPE_TYPE_LINEAR = "linear_fade" # From previous
SUPPORTED_ENVELOPE_TYPES = [ENVELOPE_TYPE_NONE, ENVELOPE_TYPE_LINEAR] # From previous


# Updated import path for sound_creator
try:
    from src.synth_functions.sound_creator import generate_single_step_audio_segment  # Used for test preview
    AUDIO_GENERATION_AVAILABLE = True # For test preview specifically
except ImportError as e:
    generate_single_step_audio_segment = None
    AUDIO_GENERATION_AVAILABLE = False
    print(
        f"Warning: Could not import 'generate_single_step_audio_segment' from 'src.synth_functions.sound_creator': {e}. "
        "Test step audio generation will be non-functional."
    )

# --- Main Application Class ---
class TrackEditorApp(QMainWindow):
    def __init__(self, prefs: Preferences = None):
        super().__init__()
        self.prefs: Preferences = prefs or load_settings()
        if not self.prefs.theme:
            self.prefs.theme = "Modern Dark"
        self.apply_preferences()
        self.setWindowTitle("Binaural Track Editor (PyQt5)")
        self.setMinimumSize(950, 600)
        self.resize(1200, 800)

        self.track_data = self._get_default_track_data()
        self.current_json_path = None

        # Autosave writes a recovery snapshot beside the track, never over it:
        # an autosave is not the user's save, and must not commit edits they
        # were still deciding about.
        self._recovery = RecoveryStore(
            None, fallback_directory=str(_recovery_fallback_directory())
        )
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(int(DEFAULT_AUTOSAVE_SECONDS * 1000))
        self._autosave_timer.timeout.connect(self._write_recovery_snapshot)
        self._autosave_timer.start()

        # Validators (reusable)
        self.int_validator_positive = QIntValidator(1, 999999, self)
        self.double_validator_non_negative = QDoubleValidator(0.0, 999999.0, 6, self)
        self.double_validator_zero_to_one = QDoubleValidator(0.0, 1.0, 6, self)
        self.double_validator = QDoubleValidator(-999999.0, 999999.0, 6, self)
        self.int_validator = QIntValidator(-999999, 999999, self)

        # Audio test attributes
        self.test_audio_output = None
        self.test_audio_io_device = None
        self.test_step_raw_audio = None
        self.is_step_test_playing = False
        self.is_step_test_paused = False
        self.current_test_step_index = -1 # Index of step whose audio is loaded, or -1
        self.test_audio_timer = QTimer(self)
        self.test_audio_timer.timeout.connect(self._update_test_audio_progress)
        self.test_audio_format = None
        self.total_test_audio_duration_ms = 0 # Used by test player UI

        self.test_step_duration = self.prefs.test_step_duration

        # Overlay clip preview attributes
        self.clip_audio_output = None
        self.clip_audio_buffer = None
        self.is_clip_playing = False

        # Initialize history and update flags early to avoid race conditions
        # when UI signals fire during setup.
        self.history = []
        self.history_index = -1
        self._voices_tree_updating = False
        self._steps_tree_updating = False
        self._clips_tree_updating = False
        self._copied_voices = []

        self._setup_ui()
        self.setStyleSheet(GLOBAL_STYLE_SHEET)
        self._update_ui_from_global_settings()
        self.refresh_steps_tree()
        self.refresh_clips_tree()
        self._update_step_actions_state()
        self._update_voice_actions_state()
        self._update_clip_actions_state()

        self.statusBar()
        self._create_menu()

        self._push_history_state()

    def _get_default_track_data(self):
        return {
            "global_settings": {
                "sample_rate": self.prefs.sample_rate if hasattr(self, "prefs") else DEFAULT_SAMPLE_RATE,
                "crossfade_duration": DEFAULT_CROSSFADE,
                "crossfade_overlap": DEFAULT_CROSSFADE_OVERLAP,
                "crossfade_curve": getattr(self.prefs, "crossfade_curve", "linear"),
                "output_filename": "my_track.flac",
                "parallel_voices": False,
                "parallel_voices_max_workers": 4,
                "parallel_max_memory_gb": sound_creator.DEFAULT_MAX_CONCURRENT_MEMORY_GB,
                "parallel_backend": "thread",
                "preserve_relative_step_loudness": False,
                "continuity_max_db_step": DEFAULT_CONTINUITY_MAX_DB_STEP,
                "continuity_window_ms": DEFAULT_CONTINUITY_WINDOW_MS,
            },
            "background_noise": {
                "file_path": "",
                "amp": 0.0,
                "pan": 0.0,
                "start_time": 0.0,
                "fade_in": 0.0,
                "fade_out": 0.0,
                "amp_envelope": [],
            },
            "clips": [],
            "steps": []
        }

    def _get_clip_duration(self, path: str) -> float:
        """Return duration of ``path`` in seconds or ``0.0`` on error."""
        try:
            info = sf.info(path)
            if info.samplerate > 0:
                return info.frames / float(info.samplerate)
        except Exception:
            pass
        return 0.0

    def _create_menu(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("File")

        new_act = QAction(self.style().standardIcon(QStyle.SP_FileIcon), "New", self)
        new_act.triggered.connect(self.new_file)
        file_menu.addAction(new_act)

        open_act = QAction(self.style().standardIcon(QStyle.SP_DialogOpenButton), "Open", self)
        open_act.triggered.connect(self.load_json)
        file_menu.addAction(open_act)

        save_act = QAction(self.style().standardIcon(QStyle.SP_DialogSaveButton), "Save", self)
        save_act.triggered.connect(self.save_json)
        file_menu.addAction(save_act)

        save_as_act = QAction(self.style().standardIcon(QStyle.SP_DialogSaveButton), "Save As", self)
        save_as_act.triggered.connect(self.save_json_as)
        file_menu.addAction(save_as_act)

        pref_act = QAction(self.style().standardIcon(QStyle.SP_FileDialogDetailedView), "Preferences", self)
        pref_act.triggered.connect(self.open_preferences)
        file_menu.addAction(pref_act)

        defaults_act = QAction("Configure Defaults", self)
        defaults_act.triggered.connect(self.open_default_voice_config)
        file_menu.addAction(defaults_act)

        file_menu.addSeparator()
        theme_menu = file_menu.addMenu("Theme")
        for name in sorted(THEMES.keys()):
            act = QAction(name, self)
            act.triggered.connect(partial(self.set_theme, name))
            theme_menu.addAction(act)

        edit_menu = menubar.addMenu("Edit")
        self.undo_act = QAction(self.style().standardIcon(QStyle.SP_ArrowBack), "Undo", self)
        self.undo_act.setShortcut("Ctrl+Z")
        self.undo_act.triggered.connect(self.undo)
        edit_menu.addAction(self.undo_act)

        self.redo_act = QAction(self.style().standardIcon(QStyle.SP_ArrowForward), "Redo", self)
        self.redo_act.setShortcut("Ctrl+Y")
        self.redo_act.triggered.connect(self.redo)
        edit_menu.addAction(self.redo_act)
        self._update_undo_redo_actions_state()

        tools_menu = menubar.addMenu("Tools")
        spec_menu_act = QAction(
            self.style().standardIcon(QStyle.SP_FileDialogContentsView),
            "Spectral Analyzer…",
            self,
        )
        spec_menu_act.setStatusTip("Open High-Resolution Spectral Analyzer (non-modal)")
        spec_menu_act.triggered.connect(self.open_spectral_analyzer)
        tools_menu.addAction(spec_menu_act)


    def set_theme(self, name):
        apply_theme(QApplication.instance(), name)
        if name == "Material":
            self.setStyleSheet(GLOBAL_STYLE_SHEET_MATERIAL)
        else:
            self.setStyleSheet(GLOBAL_STYLE_SHEET)
        if hasattr(self, "prefs"):
            self.prefs.theme = name
            save_settings(self.prefs)

    def open_preferences(self):
        dialog = PreferencesDialog(self.prefs, self)
        if dialog.exec_() == QDialog.Accepted:
            self.prefs = dialog.get_preferences()
            save_settings(self.prefs)
            self.apply_preferences()
            # Update runtime values from new preferences
            self.test_step_duration = self.prefs.test_step_duration
            # Update sample rate field if preferences changed
            if hasattr(self, "sr_entry"):
                self.sr_entry.setText(str(self.prefs.sample_rate))
                self._update_global_settings_from_ui()
            # Sync crossfade curve into current track settings
            if "global_settings" in self.track_data:
                self.track_data["global_settings"]["crossfade_curve"] = self.prefs.crossfade_curve

    def open_default_voice_config(self):
        from src.ui.default_voice_dialog import DefaultVoiceDialog
        dialog = DefaultVoiceDialog(self.prefs, self)
        if dialog.exec_() == QDialog.Accepted:
            self.prefs.default_voice = dialog.get_default_voice()
            save_settings(self.prefs)

    def open_noise_generator(self):
        existing = getattr(self, "noise_generator_dialog", None)
        if existing and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return

        dialog = NoiseGeneratorDialog(self)
        dialog.setWindowModality(Qt.NonModal)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda: setattr(self, "noise_generator_dialog", None))
        self.noise_generator_dialog = dialog
        dialog.show()

    def open_frequency_tester(self):
        existing = getattr(self, "frequency_tester_dialog", None)
        if existing and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return

        dialog = FrequencyTesterDialog(self, self.prefs)
        dialog.setWindowModality(Qt.NonModal)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda: setattr(self, "frequency_tester_dialog", None))
        self.frequency_tester_dialog = dialog
        dialog.show()

    def open_binaural_encoder(self):
        dialog = BinauralEncoderDialog(self)
        dialog.exec_()

    def open_audio_thresholder(self):
        from src.ui.audio_thresholder_dialog import AudioThresholderDialog
        dialog = AudioThresholderDialog(self.prefs, self)
        if dialog.exec_() == QDialog.Accepted:
            self.prefs.target_output_amplitude = dialog.get_target_amplitude()
            save_settings(self.prefs)

    def open_subliminal_dialog(self):
        selected_step_index = self.get_selected_step_index()
        if selected_step_index is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Subliminal", "Please select exactly one step first.")
            return
        dialog = SubliminalDialog(self, app_ref=self, step_index=selected_step_index)
        if dialog.exec_() == QDialog.Accepted:
            self.refresh_steps_tree()
            if 0 <= selected_step_index < self.step_model.rowCount():
                idx = self.step_model.index(selected_step_index, 0)
                self.steps_tree.setCurrentIndex(idx)
                QTimer.singleShot(0, lambda: self._select_last_voice_in_current_step())
            self._push_history_state()

    def _setup_ui(self):
        """Setup the widget-based interface."""
        self._setup_widget_ui()

    def open_timeline_visualizer(self):
        """Display the timeline visualizer for the current track data."""
        try:
            visualize_track_timeline(self.track_data)
        except Exception as e:
            QMessageBox.warning(self, "Timeline Error", f"Failed to display timeline: {e}")

    def open_spectral_analyzer(self):
        """Open the non-modal High-Resolution Spectral Analyzer window."""
        from src.ui.spectral_analyzer_dialog import SpectralAnalyzerDialog

        existing = getattr(self, "spectral_analyzer_dialog", None)
        if existing and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return

        dialog = SpectralAnalyzerDialog(self, app_ref=self)
        dialog.setWindowModality(Qt.NonModal)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda: setattr(self, "spectral_analyzer_dialog", None))
        self.spectral_analyzer_dialog = dialog
        dialog.show()

    def apply_preferences(self):
        app = QApplication.instance()
        if self.prefs.font_family or self.prefs.font_size:
            font = QFont(self.prefs.font_family or app.font().family(), self.prefs.font_size)
            app.setFont(font)
        apply_theme(app, self.prefs.theme)
        self.setStyleSheet(GLOBAL_STYLE_SHEET)

    def _setup_widget_ui(self):
        # Central Widget and Main Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 8, 10, 8)
        main_layout.setSpacing(8)

        # --- Toolbar for Tools ---
        toolbar = self.addToolBar("Tools")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        noise_act = QAction(self.style().standardIcon(QStyle.SP_MediaVolume), "Noise Gen", self)
        noise_act.setStatusTip("Open Noise Generator")
        noise_act.triggered.connect(self.open_noise_generator)
        toolbar.addAction(noise_act)

        freq_act = QAction(self.style().standardIcon(QStyle.SP_MediaPlay), "Freq Tester", self)
        freq_act.setStatusTip("Open Frequency Tester")
        freq_act.triggered.connect(self.open_frequency_tester)
        toolbar.addAction(freq_act)

        bin_act = QAction(self.style().standardIcon(QStyle.SP_ComputerIcon), "Binaural Enc", self)
        bin_act.setStatusTip("Open Binaural Encoder")
        bin_act.triggered.connect(self.open_binaural_encoder)
        toolbar.addAction(bin_act)

        thresh_act = QAction(self.style().standardIcon(QStyle.SP_FileDialogContentsView), "Thresholder", self)
        thresh_act.setStatusTip("Open Audio Thresholder")
        thresh_act.triggered.connect(self.open_audio_thresholder)
        toolbar.addAction(thresh_act)

        self.sub_act = QAction(self.style().standardIcon(QStyle.SP_MessageBoxInformation), "Subliminal", self)
        self.sub_act.setStatusTip("Add Subliminal Voice")
        self.sub_act.triggered.connect(self.open_subliminal_dialog)
        toolbar.addAction(self.sub_act)

        timeline_act = QAction(self.style().standardIcon(QStyle.SP_FileDialogListView), "Timeline", self)
        timeline_act.setStatusTip("View Timeline Visualizer")
        timeline_act.triggered.connect(self.open_timeline_visualizer)
        toolbar.addAction(timeline_act)

        spec_act = QAction(self.style().standardIcon(QStyle.SP_FileDialogDetailedView), "Spectral Analyzer", self)
        spec_act.setStatusTip("Open High-Resolution Spectral Analyzer")
        spec_act.triggered.connect(self.open_spectral_analyzer)
        toolbar.addAction(spec_act)

        # --- Top Studio Transport & Generate Bar ---
        transport_bar = QFrame()
        transport_bar.setObjectName("transportBar")
        transport_layout = QHBoxLayout(transport_bar)
        transport_layout.setContentsMargins(10, 6, 10, 6)
        transport_layout.setSpacing(8)

        self.test_step_play_pause_button = QPushButton("Play")
        self.test_step_play_pause_button.setObjectName("toolAction")
        self.test_step_play_pause_button.setToolTip("Play / Pause step preview")
        self.test_step_play_pause_button.setMinimumWidth(54)
        self.test_step_play_pause_button.clicked.connect(self.on_play_pause_step_test)
        transport_layout.addWidget(self.test_step_play_pause_button)

        self.test_step_stop_button = QPushButton("■")
        self.test_step_stop_button.setObjectName("toolAction")
        self.test_step_stop_button.setToolTip("Stop step preview")
        self.test_step_stop_button.setFixedWidth(34)
        self.test_step_stop_button.clicked.connect(self.on_stop_step_test)
        transport_layout.addWidget(self.test_step_stop_button)

        self.test_step_reset_button = QPushButton("↺")
        self.test_step_reset_button.setObjectName("toolAction")
        self.test_step_reset_button.setToolTip("Reset step preview audio")
        self.test_step_reset_button.setFixedWidth(34)
        self.test_step_reset_button.clicked.connect(self.on_reset_step_test)
        transport_layout.addWidget(self.test_step_reset_button)

        self.test_step_time_label = QLabel("00:00.0 / 00:00.0")
        self.test_step_time_label.setObjectName("monoTimeLabel")
        self.test_step_time_label.setMinimumWidth(120)
        transport_layout.addWidget(self.test_step_time_label)

        self.test_step_time_slider = QSlider(Qt.Horizontal)
        self.test_step_time_slider.sliderMoved.connect(self.on_test_slider_moved)
        self.test_step_time_slider.sliderReleased.connect(self.on_test_slider_released)
        transport_layout.addWidget(self.test_step_time_slider, 1)

        preview_dur_lbl = QLabel("Preview:")
        preview_dur_lbl.setObjectName("mutedLabel")
        transport_layout.addWidget(preview_dur_lbl)
        self.test_step_duration_spin = QDoubleSpinBox()
        self.test_step_duration_spin.setDecimals(1)
        self.test_step_duration_spin.setRange(0.0, 9999.0)
        self.test_step_duration_spin.setSuffix(" s")
        self.test_step_duration_spin.setValue(self.test_step_duration)
        self.test_step_duration_spin.setMaximumWidth(86)
        self.test_step_duration_spin.setToolTip("Preview duration (0 = full step)")
        self.test_step_duration_spin.valueChanged.connect(self.on_test_duration_changed)
        transport_layout.addWidget(self.test_step_duration_spin)

        self.generate_button = QPushButton("▶▶  Generate Audio")
        self.generate_button.setObjectName("primaryAction")
        self.generate_button.setMinimumHeight(34)
        self.generate_button.setToolTip("Generate audio for the entire track")
        self.generate_button.clicked.connect(self.generate_audio_action)
        transport_layout.addWidget(self.generate_button)

        self.generate_selected_button = QPushButton("Selected")
        self.generate_selected_button.setMinimumHeight(34)
        self.generate_selected_button.setToolTip("Generate audio for selected steps only")
        self.generate_selected_button.clicked.connect(self.generate_selected_audio_action)
        transport_layout.addWidget(self.generate_selected_button)

        main_layout.addWidget(transport_bar)

        # --- Collapsible Entrainment Timeline ---
        self.timeline_section = TimelineSection(self)
        self.timeline_section.stepSelected.connect(self._on_timeline_step_selected)
        main_layout.addWidget(self.timeline_section)

        # --- Main 3-Column Workspace Splitter ---
        main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(main_splitter, 1)

        # =====================================================================
        # COLUMN 1 (LEFT): STEPS (Drag-and-Drop Reorderable)
        # =====================================================================
        steps_outer_widget = QWidget()
        steps_outer_layout = QVBoxLayout(steps_outer_widget)
        steps_outer_layout.setContentsMargins(0, 0, 0, 0)
        steps_outer_widget.setMinimumWidth(220)
        main_splitter.addWidget(steps_outer_widget)

        self.steps_groupbox = QGroupBox("STEPS (0)")
        steps_groupbox_layout = QVBoxLayout(self.steps_groupbox)
        steps_groupbox_layout.setContentsMargins(8, 10, 8, 8)
        steps_groupbox_layout.setSpacing(6)
        steps_outer_layout.addWidget(self.steps_groupbox)

        # Compact Steps action bar
        steps_toolbar = QHBoxLayout()
        steps_toolbar.setContentsMargins(0, 0, 0, 0)
        steps_toolbar.setSpacing(2)

        self.add_step_button = QPushButton("+ Add Step")
        self.add_step_button.setObjectName("toolAction")
        self.add_step_button.clicked.connect(self.add_step)
        steps_toolbar.addWidget(self.add_step_button)

        self.remove_step_button = QPushButton("Delete")
        self.remove_step_button.setObjectName("toolAction")
        self.remove_step_button.clicked.connect(self.remove_step)
        steps_toolbar.addWidget(self.remove_step_button)

        self.edit_duration_button = QPushButton("Dur")
        self.edit_duration_button.setObjectName("toolAction")
        self.edit_duration_button.setToolTip("Edit Step Duration")
        self.edit_duration_button.clicked.connect(self.edit_step_duration)
        steps_toolbar.addWidget(self.edit_duration_button)

        self.edit_description_button = QPushButton("Desc")
        self.edit_description_button.setObjectName("toolAction")
        self.edit_description_button.setToolTip("Edit Step Description")
        self.edit_description_button.clicked.connect(self.edit_step_description)
        steps_toolbar.addWidget(self.edit_description_button)

        steps_toolbar.addStretch(1)

        # Secondary step buttons kept as real buttons (for state sync) and surfaced via overflow menu
        self.load_external_step_button = QPushButton("Load External Step", self)
        self.load_external_step_button.clicked.connect(self.load_external_step)
        self.load_external_step_button.hide()

        self.duplicate_step_button = QPushButton("Duplicate Step", self)
        self.duplicate_step_button.clicked.connect(self.duplicate_step)
        self.duplicate_step_button.hide()

        self.create_end_state_button = QPushButton("Create End State Step", self)
        self.create_end_state_button.clicked.connect(self.create_end_state_step)
        self.create_end_state_button.hide()

        self.move_step_up_button = QPushButton("Move Up", self)
        self.move_step_up_button.clicked.connect(lambda: self.move_step(-1))
        self.move_step_up_button.hide()

        self.move_step_down_button = QPushButton("Move Down", self)
        self.move_step_down_button.clicked.connect(lambda: self.move_step(1))
        self.move_step_down_button.hide()

        self.steps_more_btn = QToolButton()
        self.steps_more_btn.setText("⋯")
        self.steps_more_btn.setToolTip("More step actions")
        self.steps_more_btn.setPopupMode(QToolButton.InstantPopup)
        steps_more_menu = QMenu(self.steps_more_btn)
        act_dup_step = steps_more_menu.addAction("Duplicate Step", self.duplicate_step)
        act_end_step = steps_more_menu.addAction("Create End State Step", self.create_end_state_step)
        act_load_ext = steps_more_menu.addAction("Load External Step…", self.load_external_step)
        steps_more_menu.addSeparator()
        act_step_up = steps_more_menu.addAction("Move Up", lambda: self.move_step(-1))
        act_step_down = steps_more_menu.addAction("Move Down", lambda: self.move_step(1))

        def _sync_step_menu():
            act_dup_step.setEnabled(self.duplicate_step_button.isEnabled())
            act_end_step.setEnabled(self.create_end_state_button.isEnabled())
            act_load_ext.setEnabled(self.load_external_step_button.isEnabled())
            act_step_up.setEnabled(self.move_step_up_button.isEnabled())
            act_step_down.setEnabled(self.move_step_down_button.isEnabled())

        steps_more_menu.aboutToShow.connect(_sync_step_menu)
        self.steps_more_btn.setMenu(steps_more_menu)
        steps_toolbar.addWidget(self.steps_more_btn)
        steps_groupbox_layout.addLayout(steps_toolbar)

        self.step_model = StepModel(self.track_data.get("steps", []))
        self.steps_tree = DraggableStepTreeView()
        self.steps_tree.setModel(self.step_model)
        self.steps_tree.setRootIsDecorated(False)
        self.steps_tree.setUniformRowHeights(False)
        self.steps_tree.setAlternatingRowColors(True)
        self.steps_tree.setColumnWidth(0, 74)
        self.steps_tree.setColumnWidth(1, 140)
        self.steps_tree.setColumnWidth(2, 56)
        self.steps_tree.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.steps_tree.setItemDelegate(HTMLDelegate(self.steps_tree))
        self.steps_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.steps_tree.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.steps_tree.selectionModel().selectionChanged.connect(
            lambda *_: self.on_step_select()
        )
        self.steps_tree.stepReordered.connect(self.reorder_step)
        self.step_model.dataChanged.connect(lambda *_: self._push_history_state())
        steps_groupbox_layout.addWidget(self.steps_tree, 1)

        steps_footer = QVBoxLayout()
        steps_footer.setSpacing(2)
        self.total_duration_label = QLabel("Total Duration: 0.00 s")
        self.total_duration_label.setObjectName("sectionTitle")
        steps_footer.addWidget(self.total_duration_label)

        self.test_step_loaded_label = QLabel("No step loaded for preview.")
        self.test_step_loaded_label.setObjectName("mutedLabel")
        self.test_step_loaded_label.setWordWrap(True)
        steps_footer.addWidget(self.test_step_loaded_label)
        steps_groupbox_layout.addLayout(steps_footer)

        # =====================================================================
        # COLUMN 2 (MIDDLE): VOICES (TOP) + OVERLAY CLIPS (BOTTOM)
        # =====================================================================
        center_splitter = QSplitter(Qt.Vertical)
        main_splitter.addWidget(center_splitter)

        # --- Voices Panel ---
        self.voices_groupbox = QGroupBox("VOICES")
        voices_groupbox_layout = QVBoxLayout(self.voices_groupbox)
        voices_groupbox_layout.setContentsMargins(8, 10, 8, 8)
        voices_groupbox_layout.setSpacing(6)
        center_splitter.addWidget(self.voices_groupbox)

        voices_toolbar = QHBoxLayout()
        voices_toolbar.setContentsMargins(0, 0, 0, 0)
        voices_toolbar.setSpacing(2)

        self.add_voice_button = QPushButton("+ Add Voice")
        self.add_voice_button.setObjectName("toolAction")
        self.add_voice_button.clicked.connect(self.add_voice)
        voices_toolbar.addWidget(self.add_voice_button)

        self.edit_voice_button = QPushButton("Edit")
        self.edit_voice_button.setObjectName("toolAction")
        self.edit_voice_button.clicked.connect(self.edit_voice)
        voices_toolbar.addWidget(self.edit_voice_button)

        self.remove_voice_button = QPushButton("Delete")
        self.remove_voice_button.setObjectName("toolAction")
        self.remove_voice_button.clicked.connect(self.remove_voice)
        voices_toolbar.addWidget(self.remove_voice_button)

        self.group_swap_button = QPushButton("⇄ Swap")
        self.group_swap_button.setObjectName("toolAction")
        self.group_swap_button.setToolTip("Swap transition start/end parameters for selected voices")
        self.group_swap_button.clicked.connect(self.group_swap_transition_parameters)
        voices_toolbar.addWidget(self.group_swap_button)

        self.duplicate_voice_button = QPushButton("Duplicate")
        self.duplicate_voice_button.setObjectName("toolAction")
        self.duplicate_voice_button.clicked.connect(self.duplicate_voice)
        voices_toolbar.addWidget(self.duplicate_voice_button)

        voices_toolbar.addStretch(1)

        # Secondary voice buttons kept for state sync and surfaced in overflow menu
        self.group_edit_button = QPushButton("Group Edit", self)
        self.group_edit_button.clicked.connect(self.group_edit_voices)
        self.group_edit_button.hide()

        self.copy_voices_button = QPushButton("Copy Voice(s)", self)
        self.copy_voices_button.clicked.connect(self.copy_selected_voices)
        self.copy_voices_button.hide()

        self.paste_voices_button = QPushButton("Paste Voice(s)", self)
        self.paste_voices_button.clicked.connect(self.paste_copied_voices)
        self.paste_voices_button.hide()

        self.save_voices_button = QPushButton("Save Voices", self)
        self.save_voices_button.clicked.connect(self.save_selected_voices)
        self.save_voices_button.hide()

        self.load_voices_button = QPushButton("Load Voices", self)
        self.load_voices_button.clicked.connect(self.load_voices_from_file)
        self.load_voices_button.hide()

        self.move_voice_up_button = QPushButton("Move Up", self)
        self.move_voice_up_button.clicked.connect(lambda: self.move_voice(-1))
        self.move_voice_up_button.hide()

        self.move_voice_down_button = QPushButton("Move Down", self)
        self.move_voice_down_button.clicked.connect(lambda: self.move_voice(1))
        self.move_voice_down_button.hide()

        self.voices_more_btn = QToolButton()
        self.voices_more_btn.setText("⋯")
        self.voices_more_btn.setToolTip("More voice actions")
        self.voices_more_btn.setPopupMode(QToolButton.InstantPopup)
        voices_more_menu = QMenu(self.voices_more_btn)
        act_group_edit = voices_more_menu.addAction("Group Edit…", self.group_edit_voices)
        voices_more_menu.addSeparator()
        act_copy_v = voices_more_menu.addAction("Copy Voice(s)", self.copy_selected_voices)
        act_paste_v = voices_more_menu.addAction("Paste Voice(s)", self.paste_copied_voices)
        voices_more_menu.addSeparator()
        act_save_v = voices_more_menu.addAction("Save Voices…", self.save_selected_voices)
        act_load_v = voices_more_menu.addAction("Load Voices…", self.load_voices_from_file)
        voices_more_menu.addSeparator()
        act_v_up = voices_more_menu.addAction("Move Up", lambda: self.move_voice(-1))
        act_v_down = voices_more_menu.addAction("Move Down", lambda: self.move_voice(1))

        def _sync_voice_menu():
            act_group_edit.setEnabled(self.group_edit_button.isEnabled())
            act_copy_v.setEnabled(self.copy_voices_button.isEnabled())
            act_paste_v.setEnabled(self.paste_voices_button.isEnabled())
            act_save_v.setEnabled(self.save_voices_button.isEnabled())
            act_load_v.setEnabled(self.load_voices_button.isEnabled())
            act_v_up.setEnabled(self.move_voice_up_button.isEnabled())
            act_v_down.setEnabled(self.move_voice_down_button.isEnabled())

        voices_more_menu.aboutToShow.connect(_sync_voice_menu)
        self.voices_more_btn.setMenu(voices_more_menu)
        voices_toolbar.addWidget(self.voices_more_btn)
        voices_groupbox_layout.addLayout(voices_toolbar)

        self.voice_model = VoiceModel([])
        self.voices_tree = QTreeView()
        self.voices_tree.setModel(self.voice_model)
        self.voices_tree.setRootIsDecorated(False)
        self.voices_tree.setUniformRowHeights(False)
        self.voices_tree.setAlternatingRowColors(True)
        self.voices_tree.setColumnWidth(0, 140)
        self.voices_tree.setColumnWidth(1, 95)
        self.voices_tree.setColumnWidth(2, 85)
        self.voices_tree.setColumnWidth(3, 75)
        self.voices_tree.setColumnWidth(4, 70)
        self.voices_tree.setColumnWidth(5, 70)
        self.voices_tree.setColumnWidth(6, 140)
        self.voices_tree.header().setStretchLastSection(True)
        self.voices_tree.setItemDelegate(HTMLDelegate(self.voices_tree))
        self.voices_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.voices_tree.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.voices_tree.selectionModel().selectionChanged.connect(
            lambda *_: self.on_voice_select()
        )
        self.voice_model.dataChanged.connect(lambda *_: self._push_history_state())
        voices_groupbox_layout.addWidget(self.voices_tree, 1)

        # --- Overlay Clips Panel ---
        self.clips_groupbox = QGroupBox("OVERLAY CLIPS (0)")
        clips_groupbox_layout = QVBoxLayout(self.clips_groupbox)
        clips_groupbox_layout.setContentsMargins(8, 10, 8, 8)
        clips_groupbox_layout.setSpacing(6)
        center_splitter.addWidget(self.clips_groupbox)

        clips_toolbar = QHBoxLayout()
        clips_toolbar.setContentsMargins(0, 0, 0, 0)
        clips_toolbar.setSpacing(2)

        self.add_clip_button = QPushButton("+ Add Clip")
        self.add_clip_button.setObjectName("toolAction")
        self.add_clip_button.clicked.connect(self.add_clip)
        clips_toolbar.addWidget(self.add_clip_button)

        self.edit_clip_button = QPushButton("Edit")
        self.edit_clip_button.setObjectName("toolAction")
        self.edit_clip_button.clicked.connect(self.edit_clip)
        clips_toolbar.addWidget(self.edit_clip_button)

        self.play_clip_button = QPushButton("Start Clip")
        self.play_clip_button.setObjectName("toolAction")
        self.play_clip_button.clicked.connect(self.on_start_stop_clip)
        clips_toolbar.addWidget(self.play_clip_button)

        clips_toolbar.addStretch(1)

        self.remove_clip_button = QPushButton("Delete")
        self.remove_clip_button.setObjectName("toolAction")
        self.remove_clip_button.clicked.connect(self.remove_clip)
        clips_toolbar.addWidget(self.remove_clip_button)
        clips_groupbox_layout.addLayout(clips_toolbar)

        self.clips_tree = QTreeWidget()
        self.clips_tree.setColumnCount(9)
        self.clips_tree.setAlternatingRowColors(True)
        self.clips_tree.setHeaderLabels([
            "File",
            "Description",
            "Start",
            "Duration",
            "Finish",
            "Amp",
            "Pan",
            "FadeIn",
            "FadeOut",
        ])
        self.clips_tree.setItemDelegate(HTMLDelegate(self.clips_tree))
        self.clips_tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.clips_tree.itemSelectionChanged.connect(self.on_clip_select)
        self.clips_tree.itemChanged.connect(self.on_clip_item_changed)
        self.clips_tree.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        clips_groupbox_layout.addWidget(self.clips_tree, 1)

        center_splitter.setSizes([380, 180])

        # =====================================================================
        # COLUMN 3 (RIGHT): SELECTED VOICE DETAILS (Inspector + Project Settings)
        # =====================================================================
        self.voice_details_groupbox = QGroupBox("SELECTED VOICE DETAILS")
        voice_details_groupbox_layout = QVBoxLayout(self.voice_details_groupbox)
        voice_details_groupbox_layout.setContentsMargins(8, 10, 8, 8)
        voice_details_groupbox_layout.setSpacing(6)
        main_splitter.addWidget(self.voice_details_groupbox)

        self.right_tabs = QTabWidget()
        voice_details_groupbox_layout.addWidget(self.right_tabs, 1)

        # Tab 1: Inspector
        inspector_tab = QWidget()
        inspector_layout = QVBoxLayout(inspector_tab)
        inspector_layout.setContentsMargins(6, 6, 6, 6)
        inspector_layout.setSpacing(6)
        self.voice_details_text = QTextEdit()
        self.voice_details_text.setReadOnly(True)
        self.voice_details_text.setFont(QFont("Consolas", 9))
        self.voice_details_text.setLineWrapMode(QTextEdit.WidgetWidth)
        inspector_layout.addWidget(self.voice_details_text, 1)
        self.right_tabs.addTab(inspector_tab, "Inspector")

        # Tab 2: Project Settings (Global Settings + File Ops)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_content = QWidget()
        settings_vbox = QVBoxLayout(settings_content)
        settings_vbox.setContentsMargins(6, 6, 6, 6)
        settings_vbox.setSpacing(10)

        # Output & Audio Settings
        globals_layout = QGridLayout()
        globals_layout.setSpacing(6)

        globals_layout.addWidget(QLabel("Sample Rate:"), 0, 0)
        self.sr_entry = QLineEdit(str(DEFAULT_SAMPLE_RATE))
        self.sr_entry.setValidator(self.int_validator_positive)
        self.sr_entry.setToolTip("Audio sample rate (Hz)")
        self.sr_entry.editingFinished.connect(self._update_studio_status_bar)
        globals_layout.addWidget(self.sr_entry, 0, 1, 1, 2)

        globals_layout.addWidget(QLabel("Crossfade (s):"), 1, 0)
        self.cf_entry = QLineEdit(str(DEFAULT_CROSSFADE))
        self.cf_entry.setValidator(self.double_validator_non_negative)
        self.cf_entry.setToolTip("Default crossfade duration between steps")
        globals_layout.addWidget(self.cf_entry, 1, 1, 1, 2)

        globals_layout.addWidget(QLabel("CF Overlap (0-1):"), 2, 0)
        self.cf_overlap_entry = QLineEdit(str(DEFAULT_CROSSFADE_OVERLAP))
        self.cf_overlap_entry.setValidator(self.double_validator_non_negative)
        self.cf_overlap_entry.setToolTip(
            "Fraction of crossfade duration that overlaps adjacent steps. 1.0 = full overlap, 0.0 = no overlap."
        )
        globals_layout.addWidget(self.cf_overlap_entry, 2, 1, 1, 2)

        globals_layout.addWidget(QLabel("Output File:"), 3, 0)
        self.outfile_entry = QLineEdit("my_track.wav")
        self.outfile_entry.setToolTip("Filename for the generated audio")
        globals_layout.addWidget(self.outfile_entry, 3, 1)
        self.browse_outfile_button = QPushButton("…")
        self.browse_outfile_button.setFixedWidth(30)
        self.browse_outfile_button.setToolTip("Browse output file")
        self.browse_outfile_button.clicked.connect(self.browse_outfile)
        globals_layout.addWidget(self.browse_outfile_button, 3, 2)

        globals_layout.addWidget(QLabel("Noise Preset:"), 4, 0)
        self.noise_file_entry = QLineEdit()
        self.noise_file_entry.setToolTip("Path to background noise preset")
        self.noise_file_entry.editingFinished.connect(self._update_studio_status_bar)
        globals_layout.addWidget(self.noise_file_entry, 4, 1)
        self.browse_noise_button = QPushButton("…")
        self.browse_noise_button.setFixedWidth(30)
        self.browse_noise_button.setToolTip("Browse noise preset")
        self.browse_noise_button.clicked.connect(self.browse_noise_file)
        globals_layout.addWidget(self.browse_noise_button, 4, 2)

        globals_layout.addWidget(QLabel("Noise Amp:"), 5, 0)
        self.noise_amp_entry = QLineEdit("0.0")
        self.noise_amp_entry.setValidator(self.double_validator)
        self.noise_amp_entry.setToolTip("Amplitude adjustment for background noise")
        globals_layout.addWidget(self.noise_amp_entry, 5, 1, 1, 2)
        globals_layout.setColumnStretch(1, 1)
        settings_vbox.addLayout(globals_layout)

        # Parallel & Loudness Continuity Options
        parallel_layout = QGridLayout()
        parallel_layout.setSpacing(6)
        self.parallel_checkbox = QCheckBox("Enable parallel voice rendering")
        self.parallel_checkbox.setToolTip(
            "Process multiple voices concurrently for each step.\n"
            "When disabled, voices are generated sequentially."
        )
        self.parallel_checkbox.toggled.connect(self._update_parallel_controls_enabled)
        self.parallel_checkbox.toggled.connect(lambda *_: self._update_studio_status_bar())
        parallel_layout.addWidget(self.parallel_checkbox, 0, 0, 1, 2)

        self.parallel_options_widget = QWidget()
        parallel_options_layout = QGridLayout(self.parallel_options_widget)
        parallel_options_layout.setContentsMargins(0, 0, 0, 0)
        parallel_options_layout.setSpacing(6)

        parallel_options_layout.addWidget(QLabel("Parallel workers:"), 0, 0)
        self.parallel_workers_spin = QSpinBox()
        self.parallel_workers_spin.setRange(0, 256)
        self.parallel_workers_spin.setValue(4)
        self.parallel_workers_spin.setSpecialValueText("Default (4)")
        self.parallel_workers_spin.setToolTip(
            "Maximum workers to use for parallel voice rendering.\n"
            "Default is 4 workers. Memory-aware batching ensures RAM\n"
            "usage stays under control for long audio generation."
        )
        parallel_options_layout.addWidget(self.parallel_workers_spin, 0, 1)

        parallel_options_layout.addWidget(QLabel("Max RAM (GB):"), 1, 0)
        self.parallel_max_memory_spin = QDoubleSpinBox()
        self.parallel_max_memory_spin.setRange(0.1, 128.0)
        self.parallel_max_memory_spin.setDecimals(2)
        self.parallel_max_memory_spin.setSingleStep(0.25)
        self.parallel_max_memory_spin.setSuffix(" GB")
        self.parallel_max_memory_spin.setValue(sound_creator.DEFAULT_MAX_CONCURRENT_MEMORY_GB)
        self.parallel_max_memory_spin.setToolTip(
            "Maximum estimated concurrent RAM usage (in GB) for parallel\n"
            "voice generation. Voices are processed in batches to stay\n"
            "within this limit. Default: 0.5GB (512MB)."
        )
        parallel_options_layout.addWidget(self.parallel_max_memory_spin, 1, 1)

        parallel_options_layout.addWidget(QLabel("Parallel backend:"), 2, 0)
        self.parallel_backend_combo = QComboBox()
        self.parallel_backend_combo.addItems(["thread", "process"])
        self.parallel_backend_combo.setToolTip(
            "Use threads for lighter tasks or processes for heavy CPU work."
        )
        parallel_options_layout.addWidget(self.parallel_backend_combo, 2, 1)

        parallel_layout.addWidget(self.parallel_options_widget, 1, 0, 3, 2)
        self._update_parallel_controls_enabled()

        continuity_tooltip = (
            "Prevents perceived loudness jumps when some voices drop out between adjacent steps."
        )
        self.preserve_relative_step_loudness_checkbox = QCheckBox(
            "Preserve relative loudness between steps"
        )
        self.preserve_relative_step_loudness_checkbox.setToolTip(continuity_tooltip)
        self.preserve_relative_step_loudness_checkbox.toggled.connect(
            self._update_continuity_controls_enabled
        )
        self.preserve_relative_step_loudness_checkbox.toggled.connect(
            lambda *_: self._update_studio_status_bar()
        )
        parallel_layout.addWidget(self.preserve_relative_step_loudness_checkbox, 4, 0, 1, 2)

        parallel_layout.addWidget(QLabel("Max adj / step (dB):"), 5, 0)
        self.continuity_max_db_step_spin = QDoubleSpinBox()
        self.continuity_max_db_step_spin.setRange(0.1, 24.0)
        self.continuity_max_db_step_spin.setDecimals(2)
        self.continuity_max_db_step_spin.setSingleStep(0.1)
        self.continuity_max_db_step_spin.setValue(DEFAULT_CONTINUITY_MAX_DB_STEP)
        self.continuity_max_db_step_spin.setToolTip(continuity_tooltip)
        parallel_layout.addWidget(self.continuity_max_db_step_spin, 5, 1)

        parallel_layout.addWidget(QLabel("Analysis window (ms):"), 6, 0)
        self.continuity_window_ms_spin = QSpinBox()
        self.continuity_window_ms_spin.setRange(5, 2000)
        self.continuity_window_ms_spin.setValue(DEFAULT_CONTINUITY_WINDOW_MS)
        self.continuity_window_ms_spin.setToolTip(continuity_tooltip)
        parallel_layout.addWidget(self.continuity_window_ms_spin, 6, 1)
        self._update_continuity_controls_enabled()
        settings_vbox.addLayout(parallel_layout)

        # Quick File Actions
        file_ops_grid = QGridLayout()
        file_ops_grid.setSpacing(6)
        self.new_file_button = QPushButton("New")
        self.new_file_button.clicked.connect(self.new_file)
        self.load_button = QPushButton("Load")
        self.load_button.clicked.connect(self.load_json)
        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(self.save_json)
        self.save_as_button = QPushButton("Save As")
        self.save_as_button.clicked.connect(self.save_json_as)
        file_ops_grid.addWidget(self.new_file_button, 0, 0)
        file_ops_grid.addWidget(self.load_button, 0, 1)
        file_ops_grid.addWidget(self.save_button, 1, 0)
        file_ops_grid.addWidget(self.save_as_button, 1, 1)
        settings_vbox.addLayout(file_ops_grid)
        settings_vbox.addStretch(1)

        settings_scroll.setWidget(settings_content)
        self.right_tabs.addTab(settings_scroll, "Project Settings")

        main_splitter.setSizes([310, 560, 320])

        # --- Status Bar Studio Info & Render Progress ---
        self.studio_status_label = QLabel("")
        self.studio_status_label.setObjectName("mutedLabel")
        self.statusBar().addWidget(self.studio_status_label, 1)

        self.generate_progress_bar = QProgressBar()
        self.generate_progress_bar.setRange(0, 100)
        self.generate_progress_bar.setValue(0)
        self.generate_progress_bar.setMaximumWidth(180)
        self.generate_progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.generate_progress_bar)

        self._update_studio_status_bar()

    def _update_studio_status_bar(self):
        if not hasattr(self, "studio_status_label"):
            return
        sr_txt = self.sr_entry.text().strip() if hasattr(self, "sr_entry") else str(DEFAULT_SAMPLE_RATE)
        try:
            sr_khz = f"{int(sr_txt) / 1000.0:g} kHz"
        except (TypeError, ValueError):
            sr_khz = f"{sr_txt} Hz"
        par_on = (
            "ON"
            if (hasattr(self, "parallel_checkbox") and self.parallel_checkbox.isChecked())
            else "OFF"
        )
        cont_on = (
            "ON"
            if (
                hasattr(self, "preserve_relative_step_loudness_checkbox")
                and self.preserve_relative_step_loudness_checkbox.isChecked()
            )
            else "OFF"
        )
        noise_path = (
            os.path.basename(self.noise_file_entry.text().strip())
            if hasattr(self, "noise_file_entry") and self.noise_file_entry.text().strip()
            else "None"
        )
        self.studio_status_label.setText(
            f"{sr_khz}  •  Parallel Rendering: {par_on}  •  "
            f"Loudness Continuity: {cont_on}  •  Noise Preset: {noise_path}"
        )

    def _on_timeline_step_selected(self, step_index: int):
        if 0 <= step_index < self.step_model.rowCount():
            sel_model = self.steps_tree.selectionModel()
            sel_model.clearSelection()
            idx = self.step_model.index(step_index, 0)
            sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            self.steps_tree.setCurrentIndex(idx)
            self.steps_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)

    def reorder_step(self, source_row: int, target_row: int):
        steps = self.track_data.get("steps", [])
        if not (0 <= source_row < len(steps) and 0 <= target_row < len(steps)):
            return
        if source_row == target_row:
            return
        step = steps.pop(source_row)
        steps.insert(target_row, step)
        self.refresh_steps_tree()
        self._on_timeline_step_selected(target_row)
        self._push_history_state()

    # --- Button State Management ---
    def _update_step_actions_state(self):
        selected_indices = self.get_selected_step_indices()
        num_selected = len(selected_indices)
        current_idx = self.get_selected_step_index()  # focused item

        is_single_selection = (num_selected == 1) and (current_idx is not None)
        has_selection = num_selected > 0
        num_steps = len(self.track_data["steps"])

        self.add_step_button.setEnabled(True)
        self.load_external_step_button.setEnabled(True)
        self.remove_step_button.setEnabled(has_selection)
        self.duplicate_step_button.setEnabled(is_single_selection)
        self.create_end_state_button.setEnabled(is_single_selection)
        self.edit_duration_button.setEnabled(has_selection)
        self.edit_description_button.setEnabled(is_single_selection)
        # Enable Add Voice if a single step is selected. Availability of the
        # actual editor will be checked when the button is pressed so that the
        # user can receive an explanatory message if the dialog failed to load.
        self.add_voice_button.setEnabled(is_single_selection)
        if hasattr(self, "sub_act"):
            self.sub_act.setEnabled(is_single_selection)

        can_move_up = has_selection and min(selected_indices) > 0
        can_move_down = has_selection and max(selected_indices) < (num_steps - 1)
        self.move_step_up_button.setEnabled(can_move_up)
        self.move_step_down_button.setEnabled(can_move_down)

        # --- Test Step Preview Button States ---
        can_test_selected_step = is_single_selection and current_idx is not None and \
                        0 <= current_idx < len(self.track_data["steps"]) and \
                        len(self.track_data["steps"][current_idx].get("voices", [])) > 0 and \
                        AUDIO_GENERATION_AVAILABLE
        
        self.test_step_play_pause_button.setEnabled(can_test_selected_step)
        
        self.test_step_stop_button.setEnabled(
            self.is_step_test_playing or self.is_step_test_paused or (self.test_step_raw_audio is not None)
        )
        
        self.test_step_reset_button.setEnabled(self.test_step_raw_audio is not None or self.current_test_step_index != -1)
        
        self.test_step_time_slider.setEnabled(self.test_step_raw_audio is not None)

        # If selection changes away from the actively playing/paused step, reset the tester.
        if self.current_test_step_index != -1 and self.current_test_step_index != current_idx:
            if self.is_step_test_playing or self.is_step_test_paused:
                print(f"Selection changed from {self.current_test_step_index} to {current_idx} while tester active. Resetting.")
                self.on_reset_step_test() 

        # If the currently loaded step becomes untestable (e.g., voices removed), reset tester.
        if not can_test_selected_step and self.current_test_step_index == current_idx and current_idx is not None:
             print(f"Currently loaded step {current_idx} became untestable. Resetting tester.")
             self.on_reset_step_test()
        
        # If no single step is selected, clear voice-related UI and potentially reset tester if it was idle.
        if not is_single_selection:
            self.voice_model.refresh([])
            self.clear_voice_details()
            self.voices_groupbox.setTitle("Voices for Selected Step")
            if self.current_test_step_index == -1 and self.test_step_raw_audio is None:
                self.test_step_loaded_label.setText("No step loaded for preview.")


    def _update_voice_actions_state(self):
        selected_voice_indices = self.get_selected_voice_indices()
        num_selected_voices = len(selected_voice_indices)
        current_voice_idx = self.get_selected_voice_index()
        current_step_idx = self.get_selected_step_index()

        is_single_step_selected = len(self.get_selected_step_indices()) == 1 and current_step_idx is not None

        # Always allow the button click when a single step is selected. If the
        # editor dialog failed to import, the handler will inform the user when
        # they attempt to add a voice.
        self.add_voice_button.setEnabled(is_single_step_selected)

        if not is_single_step_selected:
            self.edit_voice_button.setEnabled(False)
            self.group_edit_button.setEnabled(False)
            self.group_swap_button.setEnabled(False)
            self.duplicate_voice_button.setEnabled(False)
            self.remove_voice_button.setEnabled(False)
            self.save_voices_button.setEnabled(False)
            self.load_voices_button.setEnabled(False)
            self.move_voice_up_button.setEnabled(False)
            self.move_voice_down_button.setEnabled(False)
            self.copy_voices_button.setEnabled(False)
            self.paste_voices_button.setEnabled(False)
            return

        has_voice_selection = num_selected_voices > 0
        is_single_voice_selection = num_selected_voices == 1

        # Enable editing whenever a single voice is selected. The click handler
        # will report an error if the dialog cannot be loaded.
        self.edit_voice_button.setEnabled(is_single_voice_selection)
        self.group_edit_button.setEnabled(num_selected_voices > 1)
        has_transition_selection = False
        if current_step_idx is not None and 0 <= current_step_idx < len(self.track_data["steps"]):
            voices = self.track_data["steps"][current_step_idx].get("voices", [])
            for vi in selected_voice_indices:
                if 0 <= vi < len(voices) and voices[vi].get("is_transition"):
                    has_transition_selection = True
                    break
        self.group_swap_button.setEnabled(has_transition_selection)
        self.duplicate_voice_button.setEnabled(is_single_voice_selection)
        self.remove_voice_button.setEnabled(has_voice_selection)
        self.save_voices_button.setEnabled(has_voice_selection)
        self.load_voices_button.setEnabled(True)

        self.copy_voices_button.setEnabled(has_voice_selection)
        self.paste_voices_button.setEnabled(bool(self._copied_voices))

        num_voices_in_current_step = 0
        current_step_idx = self.get_selected_step_index()
        if current_step_idx is not None and 0 <= current_step_idx < len(self.track_data["steps"]):
            num_voices_in_current_step = len(self.track_data["steps"][current_step_idx].get("voices", []))


        can_move_voice_up = has_voice_selection and min(selected_voice_indices) > 0
        can_move_voice_down = has_voice_selection and max(selected_voice_indices) < (num_voices_in_current_step - 1)
        self.move_voice_up_button.setEnabled(can_move_voice_up)
        self.move_voice_down_button.setEnabled(can_move_voice_down)

    def _update_clip_actions_state(self):
        selected_items = self.clips_tree.selectedItems()
        has_selection = len(selected_items) > 0
        is_single = len(selected_items) == 1
        self.edit_clip_button.setEnabled(is_single)
        self.remove_clip_button.setEnabled(has_selection)
        self.play_clip_button.setEnabled(is_single or self.is_clip_playing)

    def _update_parallel_controls_enabled(self):
        enabled = self.parallel_checkbox.isChecked()
        self.parallel_options_widget.setVisible(enabled)
        self.parallel_workers_spin.setEnabled(enabled)
        self.parallel_max_memory_spin.setEnabled(enabled)
        self.parallel_backend_combo.setEnabled(enabled)

    def _update_continuity_controls_enabled(self):
        enabled = self.preserve_relative_step_loudness_checkbox.isChecked()
        self.continuity_max_db_step_spin.setEnabled(enabled)
        self.continuity_window_ms_spin.setEnabled(enabled)

    @pyqtSlot()
    def on_clip_select(self):
        self._update_clip_actions_state()

    # --- Internal Data Handling ---
    def _update_global_settings_from_ui(self):
        try:
            sr_str = self.sr_entry.text()
            cf_str = self.cf_entry.text()
            cf_overlap_str = self.cf_overlap_entry.text()
            outfile = self.outfile_entry.text().strip()
            noise_file = self.noise_file_entry.text().strip()
            noise_amp_str = self.noise_amp_entry.text()
            if not sr_str: raise ValueError("Sample rate cannot be empty.")
            sr = int(sr_str)
            if sr <= 0: raise ValueError("Sample rate must be positive.")
            self.track_data["global_settings"]["sample_rate"] = sr
            if not cf_str: raise ValueError("Crossfade duration cannot be empty.")
            cf_str_safe = cf_str.replace(',', '.')
            cf = float(cf_str_safe)
            if cf < 0: raise ValueError("Crossfade duration cannot be negative.")
            self.track_data["global_settings"]["crossfade_duration"] = cf
            if not cf_overlap_str: raise ValueError("Crossfade overlap cannot be empty.")
            cf_overlap = float(cf_overlap_str.replace(",", "."))
            if cf_overlap < 0 or cf_overlap > 1:
                raise ValueError("Crossfade overlap must be between 0.0 and 1.0.")
            self.track_data["global_settings"]["crossfade_overlap"] = cf_overlap
            # Ensure step start times reflect any change in crossfade parameters
            self._recalculate_step_start_times()
            if not outfile: raise ValueError("Output filename cannot be empty.")
            if any(c in outfile for c in '<>:"/\\|?*'):
                raise ValueError("Output filename contains invalid characters.")
            self.track_data["global_settings"]["output_filename"] = outfile

            self.track_data.setdefault(
                "background_noise",
                {
                    "file_path": "",
                    "amp": 0.0,
                    "pan": 0.0,
                    "start_time": 0.0,
                    "fade_in": 0.0,
                    "fade_out": 0.0,
                    "amp_envelope": [],
                },
            )
            self.track_data["background_noise"]["file_path"] = noise_file
            try:
                noise_amp = float(noise_amp_str) if noise_amp_str else 0.0
            except ValueError:
                raise ValueError("Invalid noise amplitude")
            self.track_data["background_noise"]["amp"] = noise_amp
            # Noise pan parameter removed from UI; value remains unchanged

            parallel_enabled = self.parallel_checkbox.isChecked()
            self.track_data["global_settings"]["parallel_voices"] = parallel_enabled

            workers_value = self.parallel_workers_spin.value()
            # Default to 4 workers when set to 0 (special value)
            self.track_data["global_settings"]["parallel_voices_max_workers"] = (
                4 if workers_value == 0 else workers_value
            )

            max_memory_gb = self.parallel_max_memory_spin.value()
            self.track_data["global_settings"]["parallel_max_memory_gb"] = max_memory_gb

            backend_value = self.parallel_backend_combo.currentText().strip().lower() or "thread"
            if backend_value not in {"thread", "process"}:
                raise ValueError("Parallel backend must be 'thread' or 'process'.")
            self.track_data["global_settings"]["parallel_backend"] = backend_value

            self.track_data["global_settings"]["preserve_relative_step_loudness"] = (
                self.preserve_relative_step_loudness_checkbox.isChecked()
            )
            self.track_data["global_settings"]["continuity_max_db_step"] = (
                self.continuity_max_db_step_spin.value()
            )
            self.track_data["global_settings"]["continuity_window_ms"] = (
                self.continuity_window_ms_spin.value()
            )

        except ValueError as e:
            QMessageBox.critical(self, "Input Error", f"Invalid global settings:\n{e}")
            return False
        except Exception as e:
            QMessageBox.critical(self, "Input Error", f"Unexpected error reading global settings:\n{e}")
            return False
        return True

    def _update_ui_from_global_settings(self):
        settings = self.track_data.get("global_settings", {})
        self.sr_entry.setText(str(settings.get("sample_rate", DEFAULT_SAMPLE_RATE)))
        self.cf_entry.setText(str(settings.get("crossfade_duration", DEFAULT_CROSSFADE)))
        self.cf_overlap_entry.setText(str(settings.get("crossfade_overlap", DEFAULT_CROSSFADE_OVERLAP)))
        self.outfile_entry.setText(settings.get("output_filename", "my_track.wav"))
        noise = self.track_data.get("background_noise", {})
        self.noise_file_entry.setText(noise.get("file_path", ""))
        self.noise_amp_entry.setText(str(noise.get("amp", 0.0)))

        self.parallel_checkbox.setChecked(bool(settings.get("parallel_voices", False)))

        workers_setting = settings.get("parallel_voices_max_workers")
        if isinstance(workers_setting, (int, float)) and workers_setting > 0:
            self.parallel_workers_spin.setValue(int(workers_setting))
        else:
            # Default to 4 workers when not specified or set to auto
            self.parallel_workers_spin.setValue(4)

        max_memory_setting = settings.get("parallel_max_memory_gb")
        if isinstance(max_memory_setting, (int, float)) and max_memory_setting > 0:
            self.parallel_max_memory_spin.setValue(float(max_memory_setting))
        else:
            # Default to 0.5GB when not specified
            self.parallel_max_memory_spin.setValue(sound_creator.DEFAULT_MAX_CONCURRENT_MEMORY_GB)

        backend_value = str(settings.get("parallel_backend", "thread")).lower()
        backend_index = self.parallel_backend_combo.findText(backend_value)
        if backend_index < 0:
            backend_index = self.parallel_backend_combo.findText(backend_value.capitalize())
        if backend_index < 0:
            backend_index = 0
        self.parallel_backend_combo.setCurrentIndex(backend_index)
        self._update_parallel_controls_enabled()

        preserve_relative = bool(settings.get("preserve_relative_step_loudness", False))
        self.preserve_relative_step_loudness_checkbox.setChecked(preserve_relative)

        continuity_max_db_step = settings.get(
            "continuity_max_db_step", DEFAULT_CONTINUITY_MAX_DB_STEP
        )
        try:
            continuity_max_db_step = float(continuity_max_db_step)
        except (TypeError, ValueError):
            continuity_max_db_step = DEFAULT_CONTINUITY_MAX_DB_STEP
        self.continuity_max_db_step_spin.setValue(continuity_max_db_step)

        continuity_window_ms = settings.get("continuity_window_ms", DEFAULT_CONTINUITY_WINDOW_MS)
        try:
            continuity_window_ms = int(float(continuity_window_ms))
        except (TypeError, ValueError):
            continuity_window_ms = DEFAULT_CONTINUITY_WINDOW_MS
        self.continuity_window_ms_spin.setValue(continuity_window_ms)
        self._update_continuity_controls_enabled()
        self._update_studio_status_bar()

    def _recalculate_step_start_times(self):
        settings = self.track_data.get("global_settings", {})
        crossfade = float(settings.get("crossfade_duration", 0.0))
        crossfade_overlap = float(settings.get("crossfade_overlap", DEFAULT_CROSSFADE_OVERLAP))
        crossfade_overlap = min(1.0, max(0.0, crossfade_overlap))
        current_time = 0.0
        for step in self.track_data.get("steps", []):
            step["start"] = current_time
            advance = float(step.get("duration", 0.0))
            if crossfade > 0.0:
                advance = max(0.0, advance - (crossfade * crossfade_overlap))
            current_time += advance

    def _update_total_duration_label(self):
        total = 0.0
        for step in self.track_data.get("steps", []):
            try:
                total += float(step.get("duration", 0.0))
            except (TypeError, ValueError):
                continue
        self.total_duration_label.setText(f"Total Duration: {total:.2f} s")

    # --- UI Refresh Functions ---
    def refresh_steps_tree(self):
        self._steps_tree_updating = True
        current_row = self.get_selected_step_index()
        selected_rows = self.get_selected_step_indices()
        self._recalculate_step_start_times()
        steps = self.track_data.get("steps", [])
        self.step_model.refresh(steps)
        if hasattr(self, "steps_groupbox"):
            self.steps_groupbox.setTitle(f"STEPS ({len(steps)})")
        sel_model = self.steps_tree.selectionModel()
        sel_model.clearSelection()
        for row in selected_rows:
            if 0 <= row < self.step_model.rowCount():
                idx = self.step_model.index(row, 0)
                sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
        if current_row is not None and 0 <= current_row < self.step_model.rowCount():
            idx = self.step_model.index(current_row, 0)
            self.steps_tree.setCurrentIndex(idx)
            self.steps_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        self.on_step_select()
        self._update_total_duration_label()
        if hasattr(self, "timeline_section"):
            self.timeline_section.update_timeline(steps, self.get_selected_step_index())
        self._steps_tree_updating = False

    def refresh_voices_tree(self):
        self._voices_tree_updating = True
        current_row = self.get_selected_voice_index()
        selected_rows = self.get_selected_voice_indices()
        self.clear_voice_details()
        selected_step_idx = self.get_selected_step_index()
        if selected_step_idx is None or len(self.get_selected_step_indices()) != 1:
            self.voice_model.refresh([])
            self.voices_groupbox.setTitle("VOICES")
            self._update_voice_actions_state()
            self._voices_tree_updating = False
            return
        try:
            step_data = self.track_data["steps"][selected_step_idx]
            voices = step_data.get("voices", [])
            step_desc = str(step_data.get("description", "") or "").strip()
        except (IndexError, KeyError):
            voices = []
            step_desc = ""
        title_suffix = f": {step_desc}" if step_desc else ""
        self.voices_groupbox.setTitle(f"VOICES (Step {selected_step_idx + 1}{title_suffix})")
        self.voice_model.refresh(voices)
        sel_model = self.voices_tree.selectionModel()
        sel_model.clearSelection()
        for row in selected_rows:
            if 0 <= row < self.voice_model.rowCount():
                idx = self.voice_model.index(row, 0)
                sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
        if current_row is not None and 0 <= current_row < self.voice_model.rowCount():
            idx = self.voice_model.index(current_row, 0)
            self.voices_tree.setCurrentIndex(idx)
            self.voices_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        self.on_voice_select()
        if hasattr(self, "timeline_section"):
            self.timeline_section.update_timeline(
                self.track_data.get("steps", []), selected_step_idx
            )
        self._voices_tree_updating = False

    def refresh_clips_tree(self):
        self._clips_tree_updating = True
        current_data = None
        current_item = self.clips_tree.currentItem()
        if current_item:
            current_data = current_item.data(0, Qt.UserRole)
        selected = set()
        for item in self.clips_tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if data is not None:
                selected.add(data)
        self.clips_tree.clear()
        clips = self.track_data.get("clips", [])
        if hasattr(self, "clips_groupbox"):
            self.clips_groupbox.setTitle(f"OVERLAY CLIPS ({len(clips)})")
        for i, clip in enumerate(clips):
            item = QTreeWidgetItem(self.clips_tree)
            item.setText(0, os.path.basename(clip.get("file_path", "")))
            item.setText(1, clip.get("description", ""))
            start = float(clip.get('start', 0.0))
            duration = float(clip.get('duration', 0.0))
            if duration <= 0 and clip.get('file_path'):
                duration = self._get_clip_duration(clip['file_path'])
                clip['duration'] = duration
            finish = start + duration
            item.setText(2, f"{start:.2f}")
            item.setText(3, f"{duration:.2f}")
            item.setText(4, f"{finish:.2f}")
            item.setText(5, str(clip.get('amp', 1.0)))
            item.setText(6, str(clip.get('pan', 0.0)))
            item.setText(7, str(clip.get('fade_in', 0.0)))
            item.setText(8, str(clip.get('fade_out', 0.0)))
            item.setFlags(item.flags() | Qt.ItemIsEditable)
            item.setData(0, Qt.UserRole, i)
            if i in selected:
                item.setSelected(True)
                if i == current_data:
                    self.clips_tree.setCurrentItem(item)
        self._update_clip_actions_state()
        self._clips_tree_updating = False

    def clear_voice_details(self):
        self.voice_details_text.clear()
        self.voice_details_groupbox.setTitle("Selected Voice Details")

    def update_voice_details(self):
        self.clear_voice_details()
        if len(self.get_selected_step_indices()) != 1 or len(self.get_selected_voice_indices()) != 1:
            return
        selected_step_idx = self.get_selected_step_index()
        selected_voice_idx = self.get_selected_voice_index()
        if selected_step_idx is None or selected_voice_idx is None: return
        try:
            voice_data = self.track_data["steps"][selected_step_idx]["voices"][selected_voice_idx]
            func_name = voice_data.get('synth_function_name', 'N/A')
            self.voice_details_groupbox.setTitle(f"Details: Step {selected_step_idx+1}, Voice {selected_voice_idx+1} ({func_name})")
            params = voice_data.get("params", {}) or {}
            
            # Build HTML content
            html = f"""
            <style>
                h3 {{ margin-bottom: 5px; color: #2DD4BF; }}
                h4 {{ margin-bottom: 5px; margin-top: 10px; color: #5EEAD4; }}
                p {{ margin: 2px 0; }}
                table {{ border-collapse: collapse; width: 100%; }}
                td {{ padding: 2px 5px; }}
                .key {{ font-weight: bold; color: #9DA7B3; }}
                .val {{ color: #E6EDF3; font-family: 'JetBrains Mono', 'Consolas', monospace; }}
                .default {{ color: #6E7681; font-style: italic; }}
            </style>
            <h3>Function: {func_name}</h3>
            <p><b>Transition:</b> {'Yes' if voice_data.get('is_transition', False) else 'No'}</p>
            """
            
            desc = voice_data.get('description', '')
            if desc:
                html += f"<p><b>Description:</b> {desc}</p>"
            
            html += "<h4>Parameters:</h4><table>"
            
            display_prefs = getattr(self.prefs, "voice_detail_display", {}) if hasattr(self, "prefs") else {}
            func_display = display_prefs.get(func_name, {}) if isinstance(display_prefs, dict) else {}
            default_params = get_default_params_for_function(func_name, voice_data.get('is_transition', False))
            all_param_names = sorted(set(default_params.keys()) | set(params.keys()))
            
            shown_any = False
            for key in all_param_names:
                cfg = func_display.get(key, {}) if isinstance(func_display, dict) else {}
                display_flag = cfg.get("display", get_default_display_flag(key)) if isinstance(cfg, dict) else get_default_display_flag(key)
                if not display_flag:
                    continue
                
                value = params.get(key, cfg.get("default", default_params.get(key))) if isinstance(cfg, dict) else params.get(key, default_params.get(key))
                
                is_default = key not in params
                val_str = f"{value:.4g}" if isinstance(value, float) else str(value)
                val_class = "val default" if is_default else "val"
                suffix = " (default)" if is_default else ""
                
                html += f"<tr><td class='key'>{key}:</td><td class='{val_class}'>{val_str}{suffix}</td></tr>"
                shown_any = True
            
            if not shown_any:
                html += "<tr><td colspan='2' class='default'>(No parameters selected for display)</td></tr>"
            
            html += "</table>"
            
            env_data = voice_data.get("volume_envelope")
            if env_data and isinstance(env_data, dict):
                env_type = env_data.get('type', 'N/A')
                html += f"<h4>Envelope:</h4><p><b>Type:</b> {env_type}</p>"
                env_params = env_data.get('params', {})
                if env_params:
                    html += "<table>"
                    for key, value in sorted(env_params.items()):
                        val_str = f"{value:.4g}" if isinstance(value, float) else str(value)
                        html += f"<tr><td class='key'>{key}:</td><td class='val'>{val_str}</td></tr>"
                    html += "</table>"
                else:
                    html += "<p class='default'>(No envelope parameters defined)</p>"
            else:
                html += "<h4>Envelope:</h4><p>None</p>"
            
            self.voice_details_text.setHtml(html)
        except (IndexError, KeyError) as e:
            print(f"Error accessing voice data for details: Step {selected_step_idx}, Voice {selected_voice_idx}. Error: {e}")
        except Exception as e:
            print(f"Unexpected error updating voice details: {e}")
            traceback.print_exc()

    def _update_clip_actions_state(self):
        selected_items = self.clips_tree.selectedItems()
        has_selection = len(selected_items) > 0
        is_single = len(selected_items) == 1
        self.edit_clip_button.setEnabled(is_single)
        self.remove_clip_button.setEnabled(has_selection)
        self.play_clip_button.setEnabled(is_single or self.is_clip_playing)

    @pyqtSlot()
    def on_clip_select(self):
        self._update_clip_actions_state()

    # --- Internal Data Handling ---
    def _update_global_settings_from_ui(self):
        try:
            sr_str = self.sr_entry.text()
            cf_str = self.cf_entry.text()
            cf_overlap_str = self.cf_overlap_entry.text()
            outfile = self.outfile_entry.text().strip()
            noise_file = self.noise_file_entry.text().strip()
            noise_amp_str = self.noise_amp_entry.text()
            if not sr_str: raise ValueError("Sample rate cannot be empty.")
            sr = int(sr_str)
            if sr <= 0: raise ValueError("Sample rate must be positive.")
            self.track_data["global_settings"]["sample_rate"] = sr
            if not cf_str: raise ValueError("Crossfade duration cannot be empty.")
            cf_str_safe = cf_str.replace(',', '.')
            cf = float(cf_str_safe)
            if cf < 0: raise ValueError("Crossfade duration cannot be negative.")
            self.track_data["global_settings"]["crossfade_duration"] = cf
            if not cf_overlap_str: raise ValueError("Crossfade overlap cannot be empty.")
            cf_overlap = float(cf_overlap_str.replace(",", "."))
            if cf_overlap < 0 or cf_overlap > 1:
                raise ValueError("Crossfade overlap must be between 0.0 and 1.0.")
            self.track_data["global_settings"]["crossfade_overlap"] = cf_overlap
            # Ensure step start times reflect any change in crossfade parameters
            self._recalculate_step_start_times()
            if not outfile: raise ValueError("Output filename cannot be empty.")
            if any(c in outfile for c in '<>:"/\\|?*'):
                raise ValueError("Output filename contains invalid characters.")
            self.track_data["global_settings"]["output_filename"] = outfile

            self.track_data.setdefault(
                "background_noise",
                {
                    "file_path": "",
                    "amp": 0.0,
                    "pan": 0.0,
                    "start_time": 0.0,
                    "fade_in": 0.0,
                    "fade_out": 0.0,
                    "amp_envelope": [],
                },
            )
            self.track_data["background_noise"]["file_path"] = noise_file
            try:
                noise_amp = float(noise_amp_str) if noise_amp_str else 0.0
            except ValueError:
                raise ValueError("Invalid noise amplitude")
            self.track_data["background_noise"]["amp"] = noise_amp
            # Noise pan parameter removed from UI; value remains unchanged

            parallel_enabled = self.parallel_checkbox.isChecked()
            self.track_data["global_settings"]["parallel_voices"] = parallel_enabled

            workers_value = self.parallel_workers_spin.value()
            # Default to 4 workers when set to 0 (special value)
            self.track_data["global_settings"]["parallel_voices_max_workers"] = (
                4 if workers_value == 0 else workers_value
            )

            max_memory_gb = self.parallel_max_memory_spin.value()
            self.track_data["global_settings"]["parallel_max_memory_gb"] = max_memory_gb

            backend_value = self.parallel_backend_combo.currentText().strip().lower() or "thread"
            if backend_value not in {"thread", "process"}:
                raise ValueError("Parallel backend must be 'thread' or 'process'.")
            self.track_data["global_settings"]["parallel_backend"] = backend_value

            self.track_data["global_settings"]["preserve_relative_step_loudness"] = (
                self.preserve_relative_step_loudness_checkbox.isChecked()
            )
            self.track_data["global_settings"]["continuity_max_db_step"] = (
                self.continuity_max_db_step_spin.value()
            )
            self.track_data["global_settings"]["continuity_window_ms"] = (
                self.continuity_window_ms_spin.value()
            )
        except ValueError as e:
            QMessageBox.critical(self, "Input Error", f"Invalid global settings:\n{e}")
            return False
        except Exception as e:
            QMessageBox.critical(self, "Input Error", f"Unexpected error reading global settings:\n{e}")
            return False
        return True

    def _update_ui_from_global_settings(self):
        settings = self.track_data.get("global_settings", {})
        self.sr_entry.setText(str(settings.get("sample_rate", DEFAULT_SAMPLE_RATE)))
        self.cf_entry.setText(str(settings.get("crossfade_duration", DEFAULT_CROSSFADE)))
        self.cf_overlap_entry.setText(str(settings.get("crossfade_overlap", DEFAULT_CROSSFADE_OVERLAP)))
        self.outfile_entry.setText(settings.get("output_filename", "my_track.wav"))
        noise = self.track_data.get("background_noise", {})
        self.noise_file_entry.setText(noise.get("file_path", ""))
        self.noise_amp_entry.setText(str(noise.get("amp", 0.0)))

        self.parallel_checkbox.setChecked(bool(settings.get("parallel_voices", False)))

        workers_setting = settings.get("parallel_voices_max_workers")
        if isinstance(workers_setting, (int, float)) and workers_setting > 0:
            self.parallel_workers_spin.setValue(int(workers_setting))
        else:
            # Default to 4 workers when not specified or set to auto
            self.parallel_workers_spin.setValue(4)

        max_memory_setting = settings.get("parallel_max_memory_gb")
        if isinstance(max_memory_setting, (int, float)) and max_memory_setting > 0:
            self.parallel_max_memory_spin.setValue(float(max_memory_setting))
        else:
            # Default to 0.5GB when not specified
            self.parallel_max_memory_spin.setValue(sound_creator.DEFAULT_MAX_CONCURRENT_MEMORY_GB)

        backend_value = str(settings.get("parallel_backend", "thread")).lower()
        backend_index = self.parallel_backend_combo.findText(backend_value)
        if backend_index < 0:
            backend_index = self.parallel_backend_combo.findText(backend_value.capitalize())
        if backend_index < 0:
            backend_index = 0
        self.parallel_backend_combo.setCurrentIndex(backend_index)
        self._update_parallel_controls_enabled()

        preserve_relative = bool(settings.get("preserve_relative_step_loudness", False))
        self.preserve_relative_step_loudness_checkbox.setChecked(preserve_relative)

        continuity_max_db_step = settings.get(
            "continuity_max_db_step", DEFAULT_CONTINUITY_MAX_DB_STEP
        )
        try:
            continuity_max_db_step = float(continuity_max_db_step)
        except (TypeError, ValueError):
            continuity_max_db_step = DEFAULT_CONTINUITY_MAX_DB_STEP
        self.continuity_max_db_step_spin.setValue(continuity_max_db_step)

        continuity_window_ms = settings.get("continuity_window_ms", DEFAULT_CONTINUITY_WINDOW_MS)
        try:
            continuity_window_ms = int(float(continuity_window_ms))
        except (TypeError, ValueError):
            continuity_window_ms = DEFAULT_CONTINUITY_WINDOW_MS
        self.continuity_window_ms_spin.setValue(continuity_window_ms)
        self._update_continuity_controls_enabled()
        self._update_studio_status_bar()

    def _recalculate_step_start_times(self):
        settings = self.track_data.get("global_settings", {})
        crossfade = float(settings.get("crossfade_duration", 0.0))
        crossfade_overlap = float(settings.get("crossfade_overlap", DEFAULT_CROSSFADE_OVERLAP))
        crossfade_overlap = min(1.0, max(0.0, crossfade_overlap))
        current_time = 0.0
        for step in self.track_data.get("steps", []):
            step["start"] = current_time
            advance = float(step.get("duration", 0.0))
            if crossfade > 0.0:
                advance = max(0.0, advance - (crossfade * crossfade_overlap))
            current_time += advance

    def _update_total_duration_label(self):
        total = 0.0
        for step in self.track_data.get("steps", []):
            try:
                total += float(step.get("duration", 0.0))
            except (TypeError, ValueError):
                continue
        self.total_duration_label.setText(f"Total Duration: {total:.2f} s")

    # --- UI Refresh Functions ---
    def refresh_steps_tree(self):
        self._steps_tree_updating = True
        current_row = self.get_selected_step_index()
        selected_rows = self.get_selected_step_indices()
        self._recalculate_step_start_times()
        steps = self.track_data.get("steps", [])
        self.step_model.refresh(steps)
        if hasattr(self, "steps_groupbox"):
            self.steps_groupbox.setTitle(f"STEPS ({len(steps)})")
        sel_model = self.steps_tree.selectionModel()
        sel_model.clearSelection()
        for row in selected_rows:
            if 0 <= row < self.step_model.rowCount():
                idx = self.step_model.index(row, 0)
                sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
        if current_row is not None and 0 <= current_row < self.step_model.rowCount():
            idx = self.step_model.index(current_row, 0)
            self.steps_tree.setCurrentIndex(idx)
            self.steps_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        self.on_step_select()
        self._update_total_duration_label()
        if hasattr(self, "timeline_section"):
            self.timeline_section.update_timeline(steps, self.get_selected_step_index())
        self._steps_tree_updating = False

    def refresh_voices_tree(self):
        self._voices_tree_updating = True
        current_row = self.get_selected_voice_index()
        selected_rows = self.get_selected_voice_indices()
        self.clear_voice_details()
        selected_step_idx = self.get_selected_step_index()
        if selected_step_idx is None or len(self.get_selected_step_indices()) != 1:
            self.voice_model.refresh([])
            self.voices_groupbox.setTitle("VOICES")
            self._update_voice_actions_state()
            self._voices_tree_updating = False
            return
        try:
            step_data = self.track_data["steps"][selected_step_idx]
            voices = step_data.get("voices", [])
            step_desc = str(step_data.get("description", "") or "").strip()
        except (IndexError, KeyError):
            voices = []
            step_desc = ""
        title_suffix = f": {step_desc}" if step_desc else ""
        self.voices_groupbox.setTitle(f"VOICES (Step {selected_step_idx + 1}{title_suffix})")
        self.voice_model.refresh(voices)
        sel_model = self.voices_tree.selectionModel()
        sel_model.clearSelection()
        for row in selected_rows:
            if 0 <= row < self.voice_model.rowCount():
                idx = self.voice_model.index(row, 0)
                sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
        if current_row is not None and 0 <= current_row < self.voice_model.rowCount():
            idx = self.voice_model.index(current_row, 0)
            self.voices_tree.setCurrentIndex(idx)
            self.voices_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        self.on_voice_select()
        if hasattr(self, "timeline_section"):
            self.timeline_section.update_timeline(
                self.track_data.get("steps", []), selected_step_idx
            )
        self._voices_tree_updating = False

    def refresh_clips_tree(self):
        self._clips_tree_updating = True
        current_data = None
        current_item = self.clips_tree.currentItem()
        if current_item:
            current_data = current_item.data(0, Qt.UserRole)
        selected = set()
        for item in self.clips_tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if data is not None:
                selected.add(data)
        self.clips_tree.clear()
        clips = self.track_data.get("clips", [])
        if hasattr(self, "clips_groupbox"):
            self.clips_groupbox.setTitle(f"OVERLAY CLIPS ({len(clips)})")
        for i, clip in enumerate(clips):
            item = QTreeWidgetItem(self.clips_tree)
            item.setData(0, Qt.DisplayRole, f"<b>{os.path.basename(clip.get('file_path', ''))}</b>")
            item.setData(0, Qt.EditRole, os.path.basename(clip.get("file_path", "")))
            
            item.setData(1, Qt.DisplayRole, clip.get("description", ""))
            item.setData(1, Qt.EditRole, clip.get("description", ""))
            
            start = float(clip.get('start', 0.0))
            duration = float(clip.get('duration', 0.0))
            if duration <= 0 and clip.get('file_path'):
                duration = self._get_clip_duration(clip['file_path'])
                clip['duration'] = duration
            finish = start + duration
            
            item.setData(2, Qt.DisplayRole, f"<font color='#88C0D0'>{start:.2f}</font>")
            item.setData(2, Qt.EditRole, f"{start:.2f}")
            
            item.setData(3, Qt.DisplayRole, f"<b>{duration:.2f}</b>")
            item.setData(3, Qt.EditRole, f"{duration:.2f}")
            
            item.setData(4, Qt.DisplayRole, f"{finish:.2f}")
            item.setData(4, Qt.EditRole, f"{finish:.2f}")
            
            item.setData(5, Qt.DisplayRole, str(clip.get('amp', 1.0)))
            item.setData(5, Qt.EditRole, str(clip.get('amp', 1.0)))
            
            item.setData(6, Qt.DisplayRole, str(clip.get('pan', 0.0)))
            item.setData(6, Qt.EditRole, str(clip.get('pan', 0.0)))
            
            item.setData(7, Qt.DisplayRole, str(clip.get('fade_in', 0.0)))
            item.setData(7, Qt.EditRole, str(clip.get('fade_in', 0.0)))
            
            item.setData(8, Qt.DisplayRole, str(clip.get('fade_out', 0.0)))
            item.setData(8, Qt.EditRole, str(clip.get('fade_out', 0.0)))
            item.setFlags(item.flags() | Qt.ItemIsEditable)
            item.setData(0, Qt.UserRole, i)
            if i in selected:
                item.setSelected(True)
                if i == current_data:
                    self.clips_tree.setCurrentItem(item)
        self._update_clip_actions_state()
        self._clips_tree_updating = False

    def clear_voice_details(self):
        self.voice_details_text.clear()
        self.voice_details_groupbox.setTitle("Selected Voice Details")

    def update_voice_details(self):
        self.clear_voice_details()
        if len(self.get_selected_step_indices()) != 1 or len(self.get_selected_voice_indices()) != 1:
            return
        selected_step_idx = self.get_selected_step_index()
        selected_voice_idx = self.get_selected_voice_index()
        if selected_step_idx is None or selected_voice_idx is None: return
        try:
            voice_data = self.track_data["steps"][selected_step_idx]["voices"][selected_voice_idx]
            func_name = voice_data.get('synth_function_name', 'N/A')
            self.voice_details_groupbox.setTitle(f"Details: Step {selected_step_idx+1}, Voice {selected_voice_idx+1} ({func_name})")
            params = voice_data.get("params", {}) or {}
            
            # Build HTML content
            html = f"""
            <style>
                h3 {{ margin-bottom: 5px; color: #2DD4BF; }}
                h4 {{ margin-bottom: 5px; margin-top: 10px; color: #5EEAD4; }}
                p {{ margin: 2px 0; }}
                table {{ border-collapse: collapse; width: 100%; }}
                td {{ padding: 2px 5px; }}
                .key {{ font-weight: bold; color: #9DA7B3; }}
                .val {{ color: #E6EDF3; font-family: 'JetBrains Mono', 'Consolas', monospace; }}
                .default {{ color: #6E7681; font-style: italic; }}
            </style>
            <h3>Function: {func_name}</h3>
            <p><b>Transition:</b> {'Yes' if voice_data.get('is_transition', False) else 'No'}</p>
            """
            
            desc = voice_data.get('description', '')
            if desc:
                html += f"<p><b>Description:</b> {desc}</p>"
            
            html += "<h4>Parameters:</h4><table>"
            
            display_prefs = getattr(self.prefs, "voice_detail_display", {}) if hasattr(self, "prefs") else {}
            func_display = display_prefs.get(func_name, {}) if isinstance(display_prefs, dict) else {}
            default_params = get_default_params_for_function(func_name, voice_data.get('is_transition', False))
            all_param_names = sorted(set(default_params.keys()) | set(params.keys()))
            
            shown_any = False
            for key in all_param_names:
                cfg = func_display.get(key, {}) if isinstance(func_display, dict) else {}
                display_flag = cfg.get("display", get_default_display_flag(key)) if isinstance(cfg, dict) else get_default_display_flag(key)
                if not display_flag:
                    continue
                
                value = params.get(key, cfg.get("default", default_params.get(key))) if isinstance(cfg, dict) else params.get(key, default_params.get(key))
                
                is_default = key not in params
                val_str = f"{value:.4g}" if isinstance(value, float) else str(value)
                val_class = "val default" if is_default else "val"
                suffix = " (default)" if is_default else ""
                
                html += f"<tr><td class='key'>{key}:</td><td class='{val_class}'>{val_str}{suffix}</td></tr>"
                shown_any = True
            
            if not shown_any:
                html += "<tr><td colspan='2' class='default'>(No parameters selected for display)</td></tr>"
            
            html += "</table>"
            
            env_data = voice_data.get("volume_envelope")
            if env_data and isinstance(env_data, dict):
                env_type = env_data.get('type', 'N/A')
                html += f"<h4>Envelope:</h4><p><b>Type:</b> {env_type}</p>"
                env_params = env_data.get('params', {})
                if env_params:
                    html += "<table>"
                    for key, value in sorted(env_params.items()):
                        val_str = f"{value:.4g}" if isinstance(value, float) else str(value)
                        html += f"<tr><td class='key'>{key}:</td><td class='val'>{val_str}</td></tr>"
                    html += "</table>"
                else:
                    html += "<p class='default'>(No envelope parameters defined)</p>"
            else:
                html += "<h4>Envelope:</h4><p>None</p>"
            
            self.voice_details_text.setHtml(html)
        except (IndexError, KeyError) as e:
            print(f"Error accessing voice data for details: Step {selected_step_idx}, Voice {selected_voice_idx}. Error: {e}")
        except Exception as e:
            print(f"Unexpected error updating voice details: {e}")
            traceback.print_exc()

    # --- Event Handlers (Slots) ---
    @pyqtSlot()
    def on_step_select(self):
        current_selected_idx = self.get_selected_step_index()

        if len(self.get_selected_step_indices()) == 1 and current_selected_idx is not None:
            self.refresh_voices_tree() # Also calls on_voice_select -> _update_voice_actions_state
            # Update the test preview label if the tester is currently idle
            if not self.is_step_test_playing and not self.is_step_test_paused and self.test_step_raw_audio is None:
                try:
                    step_data = self.track_data["steps"][current_selected_idx]
                    try:
                        step_duration = float(step_data.get("duration", 0.0))
                    except (TypeError, ValueError):
                        step_duration = 0.0
                    if hasattr(self, "test_step_duration_spin"):
                        max_val = step_duration if step_duration > 0.0 else 9999.0
                        self.test_step_duration_spin.setMaximum(max_val)
                        if step_duration > 0.0 and self.test_step_duration_spin.value() > step_duration:
                            self.test_step_duration_spin.setValue(step_duration)
                    step_desc = step_data.get("description", "N/A")
                    is_testable = len(step_data.get("voices", [])) > 0 and AUDIO_GENERATION_AVAILABLE
                    short_desc = f"{step_desc[:30]}{'...' if len(step_desc) > 30 else ''}"
                    if is_testable:
                        self.test_step_loaded_label.setText(f"Ready: {short_desc}")
                    else:
                        self.test_step_loaded_label.setText(f"Info: {short_desc} (not testable)")
                except IndexError:
                    self.test_step_loaded_label.setText("Error: Step not found.")
        else:
            # No single step selected (0 or multiple)
            self.voice_model.refresh([])
            self.clear_voice_details()
            self.voices_groupbox.setTitle("Voices for Selected Step")
            if not self.is_step_test_playing and not self.is_step_test_paused and self.test_step_raw_audio is None:
                self.test_step_loaded_label.setText("No step loaded for preview.")
            if hasattr(self, "test_step_duration_spin"):
                self.test_step_duration_spin.setMaximum(9999.0)
            self._update_voice_actions_state() # Update voice buttons if step selection changes to non-single

        self._update_step_actions_state() # Update all step and test preview button states
        if hasattr(self, "timeline_section"):
            self.timeline_section.set_selected_step(current_selected_idx)

    @pyqtSlot()
    def on_voice_select(self):
        self._update_voice_actions_state()
        self.update_voice_details()



    @pyqtSlot(QTreeWidgetItem, int)
    def on_clip_item_changed(self, item, column):
        if self._clips_tree_updating or column != 1:
            return
        idx = item.data(0, Qt.UserRole)
        if idx is None:
            return
        try:
            new_desc = item.text(1).strip()
            self.track_data["clips"][idx]["description"] = new_desc
            self._push_history_state()
        except Exception as e:
            print(f"Error updating clip description: {e}")

    # --- Action Methods (File Ops, Step/Voice Ops) ---
    @pyqtSlot()
    def new_file(self):
        if self.is_step_test_playing or self.is_step_test_paused or self.test_step_raw_audio:
            self.on_reset_step_test() # Reset tester before loading new file content
        if self.is_clip_playing:
            self._stop_clip_playback()
        self.track_data = self._get_default_track_data()
        self.current_json_path = None
        self._update_ui_from_global_settings()
        self.refresh_clips_tree()
        self.refresh_steps_tree() # This calls on_step_select -> _update_step_actions_state
        self.setWindowTitle("Binaural Track Editor (PyQt5) - New File")
        QMessageBox.information(self, "New File", "New track created.")
        self._push_history_state()

    @pyqtSlot()
    def load_json(self):
        if self.is_step_test_playing or self.is_step_test_paused or self.test_step_raw_audio:
            self.on_reset_step_test() # Reset tester before loading new file content
        if self.is_clip_playing:
            self._stop_clip_playback()
        filepath, _ = QFileDialog.getOpenFileName(self, "Load Track JSON", "", "JSON files (*.json);;All files (*.*)")
        if not filepath: return
        try:
            loaded_data = sound_creator.load_track_from_json(filepath)
            if loaded_data and isinstance(loaded_data.get("steps"), list) and isinstance(loaded_data.get("global_settings"), dict):
                self.track_data = loaded_data
                self.track_data.setdefault(
                    "background_noise",
                    {
                        "file_path": "",
                        "amp": 0.0,
                        "pan": 0.0,
                        "start_time": 0.0,
                        "fade_in": 0.0,
                        "fade_out": 0.0,
                        "amp_envelope": [],
                    },
                )
                self.track_data.setdefault("clips", [])
                self.track_data["global_settings"].setdefault(
                    "preserve_relative_step_loudness", False
                )
                self.track_data["global_settings"].setdefault(
                    "continuity_max_db_step", DEFAULT_CONTINUITY_MAX_DB_STEP
                )
                self.track_data["global_settings"].setdefault(
                    "continuity_window_ms", DEFAULT_CONTINUITY_WINDOW_MS
                )
                self.current_json_path = filepath
                self.setWindowTitle(f"Binaural Track Editor (PyQt5) - {os.path.basename(filepath)}")
                self._update_ui_from_global_settings()
                self.refresh_steps_tree() # This calls on_step_select -> _update_step_actions_state
                self.refresh_clips_tree()
                QMessageBox.information(self, "Load Success", f"Track loaded from\n{filepath}")
                # A snapshot newer than the file just opened is unsaved work
                # from a session that did not close cleanly.
                self._offer_recovery(filepath)
                self._push_history_state()
            elif loaded_data is not None:
                QMessageBox.critical(self, "Load Error", "Invalid JSON structure for track data.")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load or process JSON file:\n{e}")
            traceback.print_exc()
        # No explicit call to _update_step/voice_actions_state here, refresh_steps_tree handles it.

    def _normalize_voice_descriptions_for_phase_locking(self):
        """Trim voice description labels used for cross-step voice matching."""
        steps = self.track_data.get("steps", []) if isinstance(self.track_data, dict) else []
        for step in steps:
            if not isinstance(step, dict):
                continue
            for voice in step.get("voices", []):
                if not isinstance(voice, dict):
                    continue
                if "description" in voice and voice.get("description") is not None:
                    voice["description"] = str(voice.get("description", "")).strip()

    @pyqtSlot()
    def save_json(self):
        self._normalize_voice_descriptions_for_phase_locking()
        if not self.current_json_path:
            self.save_json_as()
        else:
            if not self._update_global_settings_from_ui(): return
            try:
                if sound_creator.save_track_to_json(self.track_data, self.current_json_path):
                    self._recovery.adopt(self.current_json_path)
                    QMessageBox.information(self, "Save Success", f"Track saved to\n{self.current_json_path}")
                    self.setWindowTitle(f"Binaural Track Editor (PyQt5) - {os.path.basename(self.current_json_path)}")
            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"Failed to save JSON file:\n{e}")
                traceback.print_exc()

    @pyqtSlot()
    def save_json_as(self):
        self._normalize_voice_descriptions_for_phase_locking()
        if not self._update_global_settings_from_ui(): return
        initial_filename = "track_definition.json"
        initial_dir = os.path.dirname(self.current_json_path) if self.current_json_path else "."
        try:
            wav_filename = self.track_data["global_settings"].get("output_filename", "my_track.wav")
            base, _ = os.path.splitext(wav_filename)
            initial_filename = base + ".json"
        except Exception: pass
        filepath, _ = QFileDialog.getSaveFileName(self, "Save Track JSON As", os.path.join(initial_dir, initial_filename), "JSON files (*.json);;All files (*.*)")
        if not filepath: return
        try:
            if sound_creator.save_track_to_json(self.track_data, filepath):
                self._recovery.adopt(filepath)
                self.current_json_path = filepath
                self.setWindowTitle(f"Binaural Track Editor (PyQt5) - {os.path.basename(filepath)}")
                QMessageBox.information(self, "Save Success", f"Track saved to\n{filepath}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save JSON file as:\n{e}")
            traceback.print_exc()

    @pyqtSlot()
    def browse_outfile(self):
        initial_filename = self.outfile_entry.text()
        initial_dir = os.path.dirname(self.current_json_path) if self.current_json_path else "."
        suggested_path = os.path.join(initial_dir, initial_filename if initial_filename else "my_track.wav")
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Select Output WAV",
            suggested_path,
            "Wave files (*.wav);;All files (*.*)"
        )
        if filepath:
            self.outfile_entry.setText(filepath)
            self.track_data["global_settings"]["output_filename"] = filepath

    @pyqtSlot()
    def browse_noise_file(self):
        current_noise_path = self.noise_file_entry.text().strip()
        initial_dir = os.path.dirname(current_noise_path) if current_noise_path else "."
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select Background Noise File",
            initial_dir,
            "Audio files (*.wav *.mp3 *.flac);;All files (*.*)"
        )
        if filepath:
            self.noise_file_entry.setText(filepath)
            self.track_data.setdefault("background_noise", {}).update({"file_path": filepath})

    @pyqtSlot()
    def load_external_step(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Load External Steps from JSON",
            "",
            "JSON files (*.json);;All files (*.*)"
        )
        if not filepath:
            return
        try:
            external_data = sound_creator.load_track_from_json(filepath)
            if not external_data or "steps" not in external_data or not isinstance(external_data["steps"], list):
                QMessageBox.critical(
                    self,
                    "Load Error",
                    "Invalid JSON structure: 'steps' key missing or not a list."
                )
                return
            external_steps = external_data["steps"]
            if not external_steps:
                QMessageBox.information(self, "Load Info", "The selected file contains no steps to load.")
                return
            current_step_count = len(self.track_data["steps"])
            loaded_count = 0
            for step_data in external_steps:
                if isinstance(step_data, dict) and "duration" in step_data and "voices" in step_data:
                    self.track_data["steps"].append(copy.deepcopy(step_data))
                    loaded_count +=1
                else:
                    QMessageBox.warning(self, "Load Warning", f"Skipping an invalid step structure: {str(step_data)[:100]}")
            if loaded_count > 0:
                self.refresh_steps_tree()
                QMessageBox.information(self, "Load Success", f"{loaded_count} step(s) loaded and added from\n{filepath}")
                if current_step_count < len(self.track_data["steps"]):
                    idx = self.step_model.index(current_step_count, 0)
                    self.steps_tree.selectionModel().clearSelection()
                    self.steps_tree.setCurrentIndex(idx)
                    self.steps_tree.selectionModel().select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                    self.steps_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
                self._push_history_state()
            else:
                QMessageBox.information(self, "Load Info", "No valid steps found to load.")
        except json.JSONDecodeError:
            QMessageBox.critical(self, "Load Error", f"Failed to decode JSON from file:\n{filepath}")
            traceback.print_exc()
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"An unexpected error occurred:\n{e}")
            traceback.print_exc()
        # refresh_steps_tree calls on_step_select which calls _update_step_actions_state

    @pyqtSlot()
    def add_step(self):
        new_step = {"duration": 10.0, "description": "New Step", "voices": []}
        selected_focused_index = self.get_selected_step_index()
        insert_index = selected_focused_index + 1 if selected_focused_index is not None else len(self.track_data["steps"])
        self.track_data["steps"].insert(insert_index, new_step)
        self.refresh_steps_tree()
        if 0 <= insert_index < self.step_model.rowCount():
            idx = self.step_model.index(insert_index, 0)
            self.steps_tree.selectionModel().clearSelection()
            self.steps_tree.setCurrentIndex(idx)
            self.steps_tree.selectionModel().select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            self.steps_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        self._push_history_state()
        # refresh_steps_tree calls on_step_select which calls _update_step_actions_state

    @pyqtSlot()
    def duplicate_step(self):
        selected_index = self.get_selected_step_index()
        if selected_index is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Duplicate Step", "Please select exactly one step to duplicate.")
            return
        try:
            original_step_data = self.track_data["steps"][selected_index]
            duplicated_step_data = copy.deepcopy(original_step_data)
            insert_index = selected_index + 1
            self.track_data["steps"].insert(insert_index, duplicated_step_data)
            self.refresh_steps_tree()
            if 0 <= insert_index < self.step_model.rowCount():
                idx = self.step_model.index(insert_index, 0)
                self.steps_tree.selectionModel().clearSelection()
                self.steps_tree.setCurrentIndex(idx)
                self.steps_tree.selectionModel().select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                self.steps_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
            self._push_history_state()
        except IndexError: QMessageBox.critical(self, "Error", "Failed to duplicate step (index out of range).")
        except Exception as e: QMessageBox.critical(self, "Error", f"Failed to duplicate step:\n{e}"); traceback.print_exc()
        # refresh_steps_tree calls on_step_select which calls _update_step_actions_state

    @pyqtSlot()
    def create_end_state_step(self):
        selected_index = self.get_selected_step_index()
        if selected_index is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Create End State Step", "Please select exactly one step to use as the previous step.")
            return
        try:
            prev_step = self.track_data["steps"][selected_index]
        except IndexError:
            QMessageBox.critical(self, "Error", "Failed to access selected step.")
            return

        new_step = copy.deepcopy(prev_step)
        for voice in new_step.get("voices", []):
            if voice.get("is_transition", False):
                params = voice.get("params", {})
                new_params = {}
                for k, v in params.items():
                    base = None
                    if k.startswith("end_"):
                        base = k[4:]
                    elif k.startswith("end"):
                        base = k[3:]
                    elif k.startswith("start_") or k.startswith("start"):
                        continue
                    if base is not None:
                        if base and base[0].isupper():
                            base = base[0].lower() + base[1:]
                        new_params[base] = v
                    else:
                        new_params[k] = v

                func_name = voice.get("synth_function_name", "")
                if func_name.endswith("_transition"):
                    func_name = func_name[:-11]
                voice["synth_function_name"] = func_name
                voice["is_transition"] = False
                voice["params"] = new_params

        insert_index = selected_index + 1
        self.track_data["steps"].insert(insert_index, new_step)
        self.refresh_steps_tree()
        if 0 <= insert_index < self.step_model.rowCount():
            idx = self.step_model.index(insert_index, 0)
            self.steps_tree.selectionModel().clearSelection()
            self.steps_tree.setCurrentIndex(idx)
            self.steps_tree.selectionModel().select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            self.steps_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        self._push_history_state()

    @pyqtSlot()
    def remove_step(self):
        selected_indices = self.get_selected_step_indices()
        if not selected_indices:
            QMessageBox.warning(self, "Remove Step(s)", "Please select one or more steps to remove.")
            return
        
        # If any of the steps to be removed is the one currently loaded in tester, reset tester
        if self.current_test_step_index in selected_indices:
            self.on_reset_step_test()

        reply = QMessageBox.question(self, "Confirm Remove", f"Are you sure you want to remove {len(selected_indices)} selected step(s)?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            try:
                for index in sorted(selected_indices, reverse=True):
                    if 0 <= index < len(self.track_data["steps"]):
                        del self.track_data["steps"][index]
                self.refresh_steps_tree()
                self._push_history_state()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to remove step(s):\n{e}"); traceback.print_exc()
        # refresh_steps_tree calls on_step_select which calls _update_step_actions_state

    @pyqtSlot()
    def edit_step_duration(self):
        selected_indices = self.get_selected_step_indices()
        if not selected_indices:
            QMessageBox.warning(self, "Edit Duration", "Please select one or more steps to edit.")
            return

        first_selected_index = selected_indices[0]
        try:
            current_duration = float(self.track_data["steps"][first_selected_index].get("duration", 0.0))
        except (IndexError, ValueError, TypeError) as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to get current duration (index {first_selected_index}):\n{e}",
            )
            return

        title = (
            f"Edit Step {first_selected_index + 1} Duration"
            if len(selected_indices) == 1
            else f"Edit Duration for {len(selected_indices)} Steps"
        )
        prompt = (
            "New Duration (s):"
            if len(selected_indices) == 1
            else "New Duration (s) for selected steps:"
        )
        new_duration, ok = QInputDialog.getDouble(self, title, prompt, current_duration, 0.001, 99999.0, 3)
        if ok and new_duration is not None:
            if new_duration <= 0:
                QMessageBox.warning(self, "Invalid Input", "Duration must be positive.")
                return
            try:
                for index in selected_indices:
                    if 0 <= index < len(self.track_data["steps"]):
                        self.track_data["steps"][index]["duration"] = new_duration
                    else:
                        raise IndexError(f"Step index {index} out of range")
                self.refresh_steps_tree()
                self._push_history_state()
            except IndexError:
                QMessageBox.critical(self, "Error", "Failed to set duration (index out of range after edit).")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to set duration:\n{e}")

    @pyqtSlot()
    def edit_step_description(self):
        selected_index = self.get_selected_step_index()
        if selected_index is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Edit Description", "Please select exactly one step to edit.")
            return
        try: current_description = str(self.track_data["steps"][selected_index].get("description", ""))
        except IndexError as e: QMessageBox.critical(self, "Error", f"Failed to get current description (index {selected_index}):\n{e}"); return
        new_description, ok = QInputDialog.getText(self, f"Edit Step {selected_index + 1} Description", "Description:", QLineEdit.Normal, current_description)
        if ok and new_description is not None:
            try:
                self.track_data["steps"][selected_index]["description"] = new_description.strip()
                self.refresh_steps_tree() # This will update the display
                self._push_history_state()
                # If this was the currently loaded step in the tester, update its label
                if self.current_test_step_index == selected_index and self.test_step_raw_audio:
                    short_desc = f"{new_description.strip()[:30]}{'...' if len(new_description.strip()) > 30 else ''}"
                    if self.is_step_test_playing:
                        self.test_step_loaded_label.setText(f"Playing: {short_desc}")
                    elif self.is_step_test_paused:
                        self.test_step_loaded_label.setText(f"Paused: {short_desc}")
                    else: # Stopped but loaded
                        self.test_step_loaded_label.setText(f"Ready: {short_desc}")
                elif self.current_test_step_index == -1 and self.test_step_raw_audio is None and self.get_selected_step_index() == selected_index:
                    # Tester is idle, and the edited step is the currently selected one
                    self.on_step_select() # Re-evaluate "Ready" label

            except IndexError: QMessageBox.critical(self, "Error", "Failed to set description (index out of range after edit).")
            except Exception as e: QMessageBox.critical(self, "Error", f"Failed to set description:\n{e}")

    @pyqtSlot(int)
    def move_step(self, direction):
        selected_indices = self.get_selected_step_indices()
        if not selected_indices:
            QMessageBox.warning(self, "Move Step", "Please select one or more steps to move.")
            return

        if self.current_test_step_index in selected_indices:
            self.on_reset_step_test()

        num_steps = len(self.track_data["steps"])
        if direction < 0:
            if min(selected_indices) == 0:
                return
            iter_indices = selected_indices
        else:
            if max(selected_indices) >= num_steps - 1:
                return
            iter_indices = sorted(selected_indices, reverse=True)

        try:
            steps = self.track_data["steps"]
            for idx in iter_indices:
                steps[idx], steps[idx + direction] = steps[idx + direction], steps[idx]
            self.refresh_steps_tree()
            sel_model = self.steps_tree.selectionModel()
            sel_model.clearSelection()
            for idx in [i + direction for i in selected_indices]:
                if 0 <= idx < self.step_model.rowCount():
                    qidx = self.step_model.index(idx, 0)
                    sel_model.select(qidx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            anchor = min(selected_indices) + direction if direction < 0 else max(selected_indices) + direction
            if 0 <= anchor < self.step_model.rowCount():
                self.steps_tree.scrollTo(self.step_model.index(anchor, 0), QAbstractItemView.PositionAtCenter)
            self._push_history_state()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to move step:\n{e}"); traceback.print_exc()

    @pyqtSlot()
    def add_voice(self):
        # If the dialog could not be loaded, the fallback implementation will
        # display an informative message when executed. Therefore we allow the
        # user to click the button even when VOICE_EDITOR_DIALOG_AVAILABLE is
        # False.
        selected_step_index = self.get_selected_step_index()
        if selected_step_index is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Add Voice", "Please select exactly one step first.")
            return
        try:
            current_voices = self.track_data["steps"][selected_step_index].get("voices", [])
            if len(current_voices) >= MAX_VOICES_PER_STEP:
                QMessageBox.warning(self, "Add Voice", f"Maximum voices per step ({MAX_VOICES_PER_STEP}) reached.")
                return
        except IndexError: QMessageBox.critical(self, "Error", "Cannot add voice (selected step index out of range)."); return
        dialog = VoiceEditorDialog(parent=self, app_ref=self, step_index=selected_step_index, voice_index=None)
        if dialog.exec_() == QDialog.Accepted:
            self.refresh_steps_tree() # This updates step voice count and calls on_step_select
            # If the modified step was the one loaded in tester and it's now testable (or was already)
            # and tester is idle, on_step_select will update the "Ready" label.
            if 0 <= selected_step_index < self.step_model.rowCount():
                idx = self.step_model.index(selected_step_index, 0)
                self.steps_tree.setCurrentIndex(idx)
                QTimer.singleShot(0, lambda: self._select_last_voice_in_current_step())
            self._push_history_state()

    def _select_last_voice_in_current_step(self):
        voice_count = self.voice_model.rowCount()
        if voice_count > 0:
            idx = self.voice_model.index(voice_count - 1, 0)
            self.voices_tree.selectionModel().clearSelection()
            self.voices_tree.setCurrentIndex(idx)
            self.voices_tree.selectionModel().select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            self.voices_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        self._update_voice_actions_state()

    @pyqtSlot()
    def edit_voice(self):
        # If the editor dialog failed to load we still allow the action so the
        # fallback dialog can inform the user about the issue.
        selected_step_index = self.get_selected_step_index()
        selected_voice_index = self.get_selected_voice_index()
        if selected_step_index is None or selected_voice_index is None or \
           len(self.get_selected_step_indices()) != 1 or len(self.get_selected_voice_indices()) != 1:
            QMessageBox.warning(self, "Edit Voice", "Please select exactly one step and one voice to edit.")
            return
        
        # If editing a voice in the currently loaded step, it might change its test audio.
        # For simplicity, reset the tester. The user can then replay.
        if self.current_test_step_index == selected_step_index and self.test_step_raw_audio:
            self.on_reset_step_test()

        dialog = VoiceEditorDialog(parent=self, app_ref=self, step_index=selected_step_index, voice_index=selected_voice_index)
        if dialog.exec_() == QDialog.Accepted:
            self.refresh_steps_tree() # This updates step voice count and calls on_step_select
            if 0 <= selected_step_index < self.step_model.rowCount():
                step_idx = self.step_model.index(selected_step_index, 0)
                self.steps_tree.setCurrentIndex(step_idx)
                if 0 <= selected_voice_index < self.voice_model.rowCount():
                    voice_idx = self.voice_model.index(selected_voice_index, 0)
                    self.voices_tree.setCurrentIndex(voice_idx)
                    self.voices_tree.scrollTo(voice_idx, QAbstractItemView.PositionAtCenter)
            self._update_voice_actions_state()
            self._push_history_state()

    @pyqtSlot()
    def group_edit_voices(self):
        selected_step_idx = self.get_selected_step_index()
        selected_voice_indices = self.get_selected_voice_indices()
        if selected_step_idx is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Group Edit", "Please select exactly one step first.")
            return
        if len(selected_voice_indices) < 2:
            QMessageBox.warning(self, "Group Edit", "Select two or more voices to edit.")
            return
        try:
            voices_list = self.track_data["steps"][selected_step_idx]["voices"]
            base_func = voices_list[selected_voice_indices[0]].get("synth_function_name", "")
            for idx in selected_voice_indices[1:]:
                if voices_list[idx].get("synth_function_name", "") != base_func:
                    QMessageBox.warning(self, "Group Edit", "Selected voices must use the same synth function.")
                    return
        except Exception as exc:
            QMessageBox.critical(self, "Group Edit", f"Failed to load voices: {exc}")
            return

        if self.current_test_step_index == selected_step_idx and self.test_step_raw_audio:
            self.on_reset_step_test()

        voices = self.track_data["steps"][selected_step_idx]["voices"]
        original = copy.deepcopy(voices[selected_voice_indices[0]])

        dialog = VoiceEditorDialog(parent=self, app_ref=self, step_index=selected_step_idx,
                                   voice_index=selected_voice_indices[0])
        if dialog.exec_() == QDialog.Accepted:
            try:
                new_data = copy.deepcopy(voices[selected_voice_indices[0]])

                # Determine which top-level fields changed
                changed_fields = {
                    k: new_data.get(k)
                    for k in ["synth_function_name", "is_transition", "volume_envelope", "description"]
                    if new_data.get(k) != original.get(k)
                }

                # Determine which individual parameters changed
                old_params = original.get("params", {})
                new_params = new_data.get("params", {})
                changed_params = {
                    k: new_params.get(k)
                    for k in set(new_params.keys()) | set(old_params.keys())
                    if new_params.get(k) != old_params.get(k)
                }

                for idx in selected_voice_indices[1:]:
                    target = voices[idx]
                    for f, val in changed_fields.items():
                        target[f] = copy.deepcopy(val)
                    if changed_params:
                        target.setdefault("params", {})
                        for p, val in changed_params.items():
                            if val is None:
                                target["params"].pop(p, None)
                            else:
                                target["params"][p] = copy.deepcopy(val)

                self.refresh_steps_tree()
                if 0 <= selected_step_idx < self.step_model.rowCount():
                    step_idx = self.step_model.index(selected_step_idx, 0)
                    self.steps_tree.setCurrentIndex(step_idx)
                sel_model = self.voices_tree.selectionModel()
                sel_model.clearSelection()
                for vi in selected_voice_indices:
                    if 0 <= vi < self.voice_model.rowCount():
                        idx_obj = self.voice_model.index(vi, 0)
                        sel_model.select(idx_obj, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                self.voices_tree.scrollTo(self.voice_model.index(selected_voice_indices[0], 0), QAbstractItemView.PositionAtCenter)
                self._update_voice_actions_state()
                self._push_history_state()
            except Exception as exc:
                QMessageBox.critical(self, "Group Edit", f"Failed to apply changes: {exc}")

    @pyqtSlot()
    def group_swap_transition_parameters(self):
        selected_step_idx = self.get_selected_step_index()
        selected_voice_indices = self.get_selected_voice_indices()
        if selected_step_idx is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Group Swap", "Please select exactly one step first.")
            return
        if not selected_voice_indices:
            QMessageBox.warning(self, "Group Swap", "Select one or more voices to swap.")
            return

        try:
            voices = self.track_data["steps"][selected_step_idx]["voices"]
        except Exception as exc:
            QMessageBox.critical(self, "Group Swap", f"Failed to load voices: {exc}")
            return

        swapped_any = False
        for idx in selected_voice_indices:
            if idx < 0 or idx >= len(voices):
                continue
            voice = voices[idx]
            if not voice.get("is_transition"):
                continue
            params = voice.get("params", {})
            for name in list(params.keys()):
                if name.startswith("start_"):
                    base = name[6:]
                    end_name = "end_" + base
                elif name.startswith("start"):
                    base = name[5:]
                    end_name = "end" + base
                else:
                    continue
                if end_name in params:
                    params[name], params[end_name] = params[end_name], params[name]
                    swapped_any = True

        if not swapped_any:
            QMessageBox.warning(self, "Group Swap", "No transition voices selected.")
            return

        self.refresh_steps_tree()
        if 0 <= selected_step_idx < self.step_model.rowCount():
            step_idx = self.step_model.index(selected_step_idx, 0)
            self.steps_tree.setCurrentIndex(step_idx)

        sel_model = self.voices_tree.selectionModel()
        sel_model.clearSelection()
        for vi in selected_voice_indices:
            if 0 <= vi < self.voice_model.rowCount():
                idx_obj = self.voice_model.index(vi, 0)
                sel_model.select(idx_obj, QItemSelectionModel.Select | QItemSelectionModel.Rows)

        if selected_voice_indices:
            self.voices_tree.scrollTo(self.voice_model.index(selected_voice_indices[0], 0), QAbstractItemView.PositionAtCenter)

        self._update_voice_actions_state()
        self._push_history_state()

    @pyqtSlot()
    def duplicate_voice(self):
        selected_step_idx = self.get_selected_step_index()
        selected_voice_idx = self.get_selected_voice_index()
        if selected_step_idx is None or selected_voice_idx is None or \
           len(self.get_selected_step_indices()) != 1 or len(self.get_selected_voice_indices()) != 1:
            QMessageBox.warning(self, "Duplicate Voice", "Please select exactly one step and one voice to duplicate.")
            return

        if self.current_test_step_index == selected_step_idx and self.test_step_raw_audio:
            self.on_reset_step_test()

        try:
            voices_list = self.track_data["steps"][selected_step_idx]["voices"]
            original_voice = voices_list[selected_voice_idx]
            duplicated_voice = copy.deepcopy(original_voice)
            insert_idx = selected_voice_idx + 1
            voices_list.insert(insert_idx, duplicated_voice)
            self.refresh_voices_tree()
            if 0 <= insert_idx < self.voice_model.rowCount():
                idx = self.voice_model.index(insert_idx, 0)
                self.voices_tree.selectionModel().clearSelection()
                self.voices_tree.setCurrentIndex(idx)
                self.voices_tree.selectionModel().select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                self.voices_tree.scrollTo(idx, QAbstractItemView.PositionAtCenter)
            self._push_history_state()
        except IndexError:
            QMessageBox.critical(self, "Error", "Failed to duplicate voice (index out of range).")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to duplicate voice:\n{e}")
            traceback.print_exc()
        self._update_voice_actions_state()

    @pyqtSlot()
    def remove_voice(self):
        selected_step_idx = self.get_selected_step_index()
        selected_voice_indices = self.get_selected_voice_indices()
        if selected_step_idx is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Remove Voice(s)", "Please select exactly one step first.")
            return
        if not selected_voice_indices:
            QMessageBox.warning(self, "Remove Voice(s)", "Please select one or more voices to remove.")
            return
        
        # If removing voices from the currently loaded step, it might become untestable or change audio.
        # Reset the tester.
        if self.current_test_step_index == selected_step_idx and self.test_step_raw_audio:
            self.on_reset_step_test()
            
        try:
            voices_list = self.track_data["steps"][selected_step_idx].get("voices")
            if not voices_list: return
            reply = QMessageBox.question(self, "Confirm Remove", f"Remove {len(selected_voice_indices)} selected voice(s) from Step {selected_step_idx + 1}?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.Yes:
                for voice_idx in sorted(selected_voice_indices, reverse=True):
                    if 0 <= voice_idx < len(voices_list): del voices_list[voice_idx]
                self.refresh_steps_tree() # This calls on_step_select, which will update tester label if idle
                self._push_history_state()
        except IndexError: QMessageBox.critical(self, "Error", "Failed to remove voice(s) (step index out of range).")
        except Exception as e: QMessageBox.critical(self, "Error", f"Failed to remove voice(s):\n{e}"); traceback.print_exc()

    @pyqtSlot()
    def copy_selected_voices(self):
        selected_step_idx = self.get_selected_step_index()
        selected_voice_indices = self.get_selected_voice_indices()
        if selected_step_idx is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Copy Voice(s)", "Please select exactly one step first.")
            return
        if not selected_voice_indices:
            QMessageBox.warning(self, "Copy Voice(s)", "Please select one or more voices to copy.")
            return
        try:
            voices_list = self.track_data["steps"][selected_step_idx]["voices"]
            self._copied_voices = [copy.deepcopy(voices_list[i]) for i in selected_voice_indices if 0 <= i < len(voices_list)]
        except Exception as e:
            QMessageBox.critical(self, "Copy Voice(s)", f"Failed to copy voices:\n{e}")
            self._copied_voices = []
        self._update_voice_actions_state()

    @pyqtSlot()
    def paste_copied_voices(self):
        if not self._copied_voices:
            QMessageBox.warning(self, "Paste Voice(s)", "No voices have been copied.")
            return
        selected_step_idx = self.get_selected_step_index()
        selected_voice_indices = self.get_selected_voice_indices()
        if selected_step_idx is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Paste Voice(s)", "Please select exactly one step to paste into.")
            return
        try:
            voices_list = self.track_data["steps"][selected_step_idx].setdefault("voices", [])
            insert_idx = max(selected_voice_indices) + 1 if selected_voice_indices else len(voices_list)
            for voice in self._copied_voices:
                voices_list.insert(insert_idx, copy.deepcopy(voice))
                insert_idx += 1
            self.refresh_voices_tree()
            sel_model = self.voices_tree.selectionModel()
            sel_model.clearSelection()
            start_idx = insert_idx - len(self._copied_voices)
            for i in range(start_idx, insert_idx):
                if 0 <= i < self.voice_model.rowCount():
                    idx = self.voice_model.index(i, 0)
                    sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            if 0 <= insert_idx - 1 < self.voice_model.rowCount():
                self.voices_tree.scrollTo(self.voice_model.index(insert_idx - 1, 0), QAbstractItemView.PositionAtCenter)
            self._push_history_state()
        except Exception as e:
            QMessageBox.critical(self, "Paste Voice(s)", f"Failed to paste voices:\n{e}")
        self._update_voice_actions_state()

    @pyqtSlot(int)
    def move_voice(self, direction):
        selected_step_idx = self.get_selected_step_index()
        selected_voice_indices = self.get_selected_voice_indices()
        if selected_step_idx is None or not selected_voice_indices or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Move Voice", "Please select one step and one or more voices to move.")
            return
        
        # Moving voices might change audio characteristics. Reset if it's the loaded step.
        if self.current_test_step_index == selected_step_idx and self.test_step_raw_audio:
            self.on_reset_step_test()

        try:
            voices_list = self.track_data["steps"][selected_step_idx]["voices"]
            num_voices = len(voices_list)

            if direction < 0:
                if min(selected_voice_indices) == 0:
                    return
                iter_indices = selected_voice_indices
            else:
                if max(selected_voice_indices) >= num_voices - 1:
                    return
                iter_indices = sorted(selected_voice_indices, reverse=True)

            for idx in iter_indices:
                voices_list[idx], voices_list[idx + direction] = voices_list[idx + direction], voices_list[idx]

            self.refresh_voices_tree()  # Calls on_voice_select -> _update_voice_actions_state

            sel_model = self.voices_tree.selectionModel()
            sel_model.clearSelection()
            for idx in [i + direction for i in selected_voice_indices]:
                if 0 <= idx < self.voice_model.rowCount():
                    qidx = self.voice_model.index(idx, 0)
                    sel_model.select(qidx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            anchor = min(selected_voice_indices) + direction if direction < 0 else max(selected_voice_indices) + direction
            if 0 <= anchor < self.voice_model.rowCount():
                self.voices_tree.scrollTo(self.voice_model.index(anchor, 0), QAbstractItemView.PositionAtCenter)

            self._push_history_state()
        except IndexError:
            QMessageBox.critical(self, "Error", "Failed to move voice (index out of range).")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An unexpected error occurred while moving voice:\n{e}")
        self._update_voice_actions_state()

    @pyqtSlot()
    def save_selected_voices(self):
        step_idx = self.get_selected_step_index()
        selected_voice_indices = self.get_selected_voice_indices()
        if step_idx is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Save Voices", "Please select exactly one step first.")
            return
        if not selected_voice_indices:
            QMessageBox.warning(self, "Save Voices", "Please select one or more voices to save.")
            return
        try:
            voices = [
                copy.deepcopy(self.track_data["steps"][step_idx]["voices"][i])
                for i in selected_voice_indices
            ]
        except Exception as exc:
            QMessageBox.critical(self, "Save Voices", f"Failed to access selected voices:\n{exc}")
            return
        presets = [
            VoicePreset(
                synth_function_name=v.get("synth_function_name", ""),
                is_transition=v.get("is_transition", False),
                params=v.get("params", {}),
                volume_envelope=v.get("volume_envelope"),
                description=v.get("description", ""),
            )
            for v in voices
        ]
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Voices",
            "",
            f"Voice Lists (*{VOICES_FILE_EXTENSION})",
        )
        if not path:
            return
        try:
            save_voice_preset_list(presets, path)
        except Exception as exc:
            QMessageBox.critical(self, "Save Voices", f"Failed to save voices:\n{exc}")

    @pyqtSlot()
    def load_voices_from_file(self):
        step_idx = self.get_selected_step_index()
        if step_idx is None or len(self.get_selected_step_indices()) != 1:
            QMessageBox.warning(self, "Load Voices", "Please select exactly one step first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Voices",
            "",
            f"Voice Lists (*{VOICES_FILE_EXTENSION})",
        )
        if not path:
            return
        try:
            presets = load_voice_preset_list(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Voices", f"Failed to load voices:\n{exc}")
            return
        if not presets:
            QMessageBox.information(self, "Load Voices", "No voices found in file.")
            return
        voices_list = self.track_data["steps"][step_idx].setdefault("voices", [])
        for preset in presets:
            voices_list.append(
                {
                    "synth_function_name": preset.synth_function_name,
                    "is_transition": preset.is_transition,
                    "params": copy.deepcopy(preset.params),
                    "volume_envelope": copy.deepcopy(preset.volume_envelope),
                    "description": preset.description,
                }
            )
        self.refresh_steps_tree()
        if voices_list:
            last = len(voices_list) - 1
            sel_model = self.voices_tree.selectionModel()
            sel_model.clearSelection()
            for i in range(last - len(presets) + 1, last + 1):
                if 0 <= i < self.voice_model.rowCount():
                    idx = self.voice_model.index(i, 0)
                    sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            if 0 <= last < self.voice_model.rowCount():
                self.voices_tree.scrollTo(self.voice_model.index(last, 0), QAbstractItemView.PositionAtCenter)
        self._push_history_state()

    @pyqtSlot()
    def add_clip(self):
        dialog = OverlayClipDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            clip = dialog.get_clip_data()
            self.track_data.setdefault("clips", []).append(clip)
            self.refresh_clips_tree()
            self._push_history_state()

    @pyqtSlot()
    def edit_clip(self):
        idx = self.get_selected_clip_index()
        if idx is None or len(self.clips_tree.selectedItems()) != 1:
            QMessageBox.warning(self, "Edit Clip", "Please select one clip to edit.")
            return
        try:
            clip_data = self.track_data.get("clips", [])[idx]
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Invalid clip: {exc}")
            return
        dialog = OverlayClipDialog(self, clip_data)
        if dialog.exec_() == QDialog.Accepted:
            self.track_data["clips"][idx] = dialog.get_clip_data()
            self.refresh_clips_tree()
            self._push_history_state()

    @pyqtSlot()
    def remove_clip(self):
        indices = self.get_selected_clip_indices()
        if not indices:
            QMessageBox.warning(self, "Remove Clip", "Please select clip(s) to remove.")
            return
        reply = QMessageBox.question(
            self,
            "Confirm Remove",
            f"Remove {len(indices)} selected clip(s)?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            for i in sorted(indices, reverse=True):
                if 0 <= i < len(self.track_data.get("clips", [])):
                    del self.track_data["clips"][i]
            self.refresh_clips_tree()
            self._push_history_state()


    @pyqtSlot()
    def on_start_stop_clip(self):
        if self.is_clip_playing:
            self._stop_clip_playback()
        else:
            self._start_clip_playback()

    def _start_clip_playback(self):
        idx = self.get_selected_clip_index()
        if idx is None or len(self.clips_tree.selectedItems()) != 1:
            QMessageBox.warning(self, "Play Clip", "Please select one clip to play.")
            return
        try:
            clip_data = self.track_data.get("clips", [])[idx]
            path = clip_data.get("file_path")
            if not path or not os.path.isfile(path):
                QMessageBox.warning(self, "Play Clip", "Clip file not found.")
                return
            data, sr = sf.read(path, always_2d=True)
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            data = np.clip(data, -1.0, 1.0)
            audio_int16 = (data * 32767).astype(np.int16)
            audio_bytes = audio_int16.tobytes()

            fmt = QAudioFormat()
            fmt.setCodec("audio/pcm")
            fmt.setSampleRate(int(sr))
            fmt.setSampleSize(16)
            fmt.setChannelCount(2)
            fmt.setByteOrder(QAudioFormat.LittleEndian)
            fmt.setSampleType(QAudioFormat.SignedInt)
            device_info = QAudioDeviceInfo.defaultOutputDevice()
            if not device_info.isFormatSupported(fmt):
                QMessageBox.warning(self, "Play Clip", "Output device does not support the required format.")
                return

            if self.clip_audio_output:
                self.clip_audio_output.stop()
                self.clip_audio_output = None

            self.clip_audio_output = QAudioOutput(fmt, self)
            self.clip_audio_output.stateChanged.connect(self._handle_clip_audio_state_change)

            self.clip_audio_buffer = QBuffer()
            self.clip_audio_buffer.setData(audio_bytes)
            self.clip_audio_buffer.open(QIODevice.ReadOnly)

            self.clip_audio_output.start(self.clip_audio_buffer)
            self.is_clip_playing = True
            self.play_clip_button.setText("Stop Clip")
            self._update_clip_actions_state()
        except Exception as e:
            QMessageBox.critical(self, "Play Clip", f"Failed to play clip:\n{e}")
            self._stop_clip_playback()

    def _stop_clip_playback(self):
        if self.clip_audio_output:
            self.clip_audio_output.stop()
            self.clip_audio_output = None
        if self.clip_audio_buffer:
            self.clip_audio_buffer.close()
            self.clip_audio_buffer = None
        self.is_clip_playing = False
        self.play_clip_button.setText("Start Clip")
        self._update_clip_actions_state()

    def _handle_clip_audio_state_change(self, state):
        if state in (QAudio.IdleState, QAudio.StoppedState):
            self._stop_clip_playback()


    # --- background rendering -----------------------------------------------

    def _render_manager(self):
        """The one manager that owns this window's render threads."""

        manager = getattr(self, "_render_jobs", None)
        if manager is None:
            from src.ui.render_job import RenderJobManager

            manager = RenderJobManager(self)
            manager.progressed.connect(self._on_render_progress)
            manager.finished.connect(self._on_render_finished)
            self._render_jobs = manager
        return manager

    def _start_render_job(self, track_data, output_path, *, label):
        """Render in the background from an immutable snapshot of the project.

        The snapshot is the point: the user may keep editing while this runs,
        and the file that appears is the project as it was when they pressed
        the button rather than whatever it became part-way through.
        """

        from src.audio.render_job import RenderSnapshot

        manager = self._render_manager()
        if manager.busy:
            QMessageBox.information(
                self,
                "Render in progress",
                "A render is already running. Wait for it to finish, or cancel "
                "it, before starting another.",
            )
            return None

        target_level = (
            self.prefs.target_output_amplitude
            if getattr(self.prefs, "apply_target_amplitude", True)
            else 1.0
        )
        snapshot = RenderSnapshot.of(
            track_data,
            output_path,
            target_level=target_level,
            label=label,
            write_manifest=bool(getattr(self.prefs, "write_export_manifest", True)),
        )
        estimate = manager.estimate(snapshot)

        self.generate_button.setEnabled(False)
        if hasattr(self, "generate_selected_button"):
            self.generate_selected_button.setEnabled(False)
        self._show_render_cancel(True)
        self.generate_progress_bar.setValue(0)
        self.generate_progress_bar.setVisible(True)
        self.statusBar().showMessage(self._render_estimate_text(snapshot, estimate))
        return manager.start(snapshot)

    @staticmethod
    def _render_estimate_text(snapshot, estimate):
        minutes = estimate["seconds"] / 60.0
        how = "measured" if estimate["measured"] else "estimated"
        return (
            f"Rendering {snapshot.label}: about {minutes:.1f} min "
            f"({how}), peak memory about "
            f"{estimate['peakBytes'] / (1024 * 1024):.0f} MB."
        )

    def _show_render_cancel(self, visible):
        button = getattr(self, "cancel_render_button", None)
        if button is None:
            from PyQt5.QtWidgets import QPushButton

            button = QPushButton("Cancel render")
            button.setToolTip(
                "Stop the running render. It stops at the next chunk boundary "
                "and no partial file is left behind."
            )
            button.clicked.connect(self._cancel_render)
            self.statusBar().addPermanentWidget(button)
            self.cancel_render_button = button
        button.setVisible(bool(visible))
        button.setEnabled(bool(visible))

    @pyqtSlot()
    def _cancel_render(self):
        manager = getattr(self, "_render_jobs", None)
        if manager is not None and manager.busy:
            manager.cancel_all()
            self.statusBar().showMessage("Cancelling render...")
            if getattr(self, "cancel_render_button", None) is not None:
                self.cancel_render_button.setEnabled(False)

    def _on_render_progress(self, _worker, fraction):
        self.generate_progress_bar.setValue(int(fraction * 100))

    def _on_render_finished(self, worker, outcome):
        self.generate_button.setEnabled(True)
        if hasattr(self, "generate_selected_button"):
            self.generate_selected_button.setEnabled(True)
        self.generate_progress_bar.setVisible(False)
        self._show_render_cancel(False)
        self.statusBar().clearMessage()

        if outcome.cancelled:
            self.statusBar().showMessage("Render cancelled; no file was written.", 8000)
            return
        if outcome.succeeded:
            metrics = outcome.metrics
            cache = ""
            if metrics.cache_hits or metrics.cache_misses:
                cache = (
                    f"\nHRTF filter cache: {metrics.cache_hits} hits, "
                    f"{metrics.cache_misses} misses."
                )
            QMessageBox.information(
                self,
                "Generation Complete",
                f"Audio file '{os.path.basename(outcome.output_path)}' generated "
                f"successfully!\nFull path: {os.path.abspath(outcome.output_path)}\n\n"
                f"{metrics.summary()}{cache}"
                + (
                    f"\nManifest: {os.path.basename(outcome.manifest_path)}"
                    if outcome.manifest_path
                    else ""
                ),
            )
            self.statusBar().showMessage(metrics.summary(), 12000)
            return
        QMessageBox.critical(
            self,
            "Generation Failed",
            f"The render did not finish: {outcome.error}\n\n"
            "No partial file was left behind. Check the console for details.",
        )

    # --- generate_audio_action ---
    @pyqtSlot()
    def generate_audio_action(self):
        self._normalize_voice_descriptions_for_phase_locking()
        if not self._update_global_settings_from_ui(): return
        # A render can take a long time and is where a crash is most likely to
        # cost something, so the snapshot is taken before it starts.
        self._write_recovery_snapshot("before rendering")
        current_track_data = self.track_data
        output_filepath = current_track_data["global_settings"].get("output_filename")
        if output_filepath and self.prefs.export_dir and not os.path.isabs(output_filepath):
            final_output_path = os.path.join(self.prefs.export_dir, output_filepath)
        else:
            final_output_path = output_filepath
        if not final_output_path:
            QMessageBox.critical(self, "Output Error", "Output filename is not specified in global settings. Please set it and try again.")
            return
        if not hasattr(sound_creator, 'generate_audio'):
            QMessageBox.critical(
                self,
                "Audio Engine Error",
                "The 'generate_audio' function is missing from 'synth_functions.sound_creator'. Cannot generate the final track."
            )
            return
        reply = QMessageBox.question(self, 'Confirm Generation', f"This will generate the audio file: {os.path.basename(output_filepath)}\nBased on the current track configuration.\n\nProceed?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.No: return
        print(f"Initiating audio generation for: {final_output_path}")
        self._start_render_job(current_track_data, final_output_path, label="Full track")

    @pyqtSlot()
    def generate_selected_audio_action(self):
        self._normalize_voice_descriptions_for_phase_locking()
        if not self._update_global_settings_from_ui():
            return

        selection = sorted({idx.row() for idx in self.steps_tree.selectionModel().selectedRows()})
        if not selection:
            QMessageBox.warning(self, "No Steps Selected", "Please select one or more steps to generate.")
            return

        selected_track = copy.deepcopy(self.track_data)
        selected_track["steps"] = [copy.deepcopy(self.track_data["steps"][i]) for i in selection]

        # Re-base start times so the earliest selected step begins at 0.
        # This prevents leading silence when generating a subset of steps.
        first_start = float(
            selected_track["steps"][0].get(
                "start", selected_track["steps"][0].get("start_time", 0)
            )
        )
        for step in selected_track["steps"]:
            step_start = float(step.get("start", step.get("start_time", 0))) - first_start
            step["start"] = max(0.0, step_start)
            step.pop("start_time", None)

        output_filepath = selected_track["global_settings"].get("output_filename")
        if output_filepath and self.prefs.export_dir and not os.path.isabs(output_filepath):
            final_output_path = os.path.join(self.prefs.export_dir, output_filepath)
        else:
            final_output_path = output_filepath
        if not final_output_path:
            QMessageBox.critical(self, "Output Error", "Output filename is not specified in global settings. Please set it and try again.")
            return

        base, ext = os.path.splitext(final_output_path)
        final_output_path = f"{base}_selection{ext}"

        if not hasattr(sound_creator, 'generate_audio'):
            QMessageBox.critical(
                self,
                "Audio Engine Error",
                "The 'generate_audio' function is missing from 'synth_functions.sound_creator'. Cannot generate the final track.",
            )
            return

        reply = QMessageBox.question(
            self,
            'Confirm Generation',
            f"This will generate the audio file: {os.path.basename(final_output_path)}\nUsing only the selected steps.\n\nProceed?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.No:
            return

        print(f"Initiating audio generation for selected steps: {final_output_path}")
        self._start_render_job(
            selected_track, final_output_path, label="Selected steps"
        )

    # --- Test Step Preview Logic ---
    def _prepare_step_test_continuity_context(self, step_index, global_settings):
        """Step tester must never synthesize non-selected steps; disable cross-step continuity warm-up."""
        _ = step_index, global_settings
        return {
            "enabled": False,
            "prev_step_reference": None,
        }

    def _generate_test_step_audio(self, step_index):
        self._normalize_voice_descriptions_for_phase_locking()
        if not AUDIO_GENERATION_AVAILABLE or generate_single_step_audio_segment is None:
            QMessageBox.warning(self, "Audio Engine Error", "Audio generation function (generate_single_step_audio_segment) not available. Cannot generate test audio.")
            return False
        try:
            step_data = self.track_data["steps"][step_index]
            global_settings = self.track_data["global_settings"]
            sample_rate = global_settings["sample_rate"]
            
            # Determine preview duration based on step length
            step_duration = 0.0
            try:
                step_duration = float(step_data.get("duration", 0.0))
            except (TypeError, ValueError):
                step_duration = 0.0

            max_preview_duration_seconds = 300.0  # Hard cap: 5 minutes
            if step_duration > 0.0:
                test_duration = min(self.test_step_duration, step_duration, max_preview_duration_seconds)
            else:
                test_duration = min(self.test_step_duration, max_preview_duration_seconds)

            continuity_context = self._prepare_step_test_continuity_context(
                step_index,
                global_settings,
            )

            # Generated through the same job core the asynchronous path uses,
            # so a synchronous caller and a backgrounded one cannot produce
            # different audio for the same step.
            from src.audio.render_job import StepPreviewSnapshot, run_step_preview

            outcome = run_step_preview(
                StepPreviewSnapshot.of(
                    step_data,
                    global_settings,
                    test_duration,
                    continuity_context=continuity_context,
                    step_index=step_index,
                )
            )
            if not outcome.succeeded:
                QMessageBox.critical(
                    self,
                    "Audio Generation Error",
                    outcome.error or "Failed to generate test audio data (empty).",
                )
                self.test_step_raw_audio = None
                return False
            audio_data_np_float32 = outcome.audio

            return self._install_test_step_audio(audio_data_np_float32, sample_rate, step_index)
        except Exception as e:
            QMessageBox.critical(self, "Test Audio Error", f"Error generating/preparing test audio for step {step_index}: {e}")
            traceback.print_exc()
            self.test_step_raw_audio = None
            if self.test_audio_output: self.test_audio_output.stop()
            self.test_audio_output = None; self.test_audio_io_device = None
            return False

    def _install_test_step_audio(self, audio_data_np_float32, sample_rate, step_index):
        """Turn generated step audio into a playable buffer and output device.

        Separate from generating it because only this half has to run on the
        GUI thread: it builds QAudioOutput and QBuffer and touches widgets.
        The generating half is what a background job now does.
        """

        try:
            # Ensure stereo
            if audio_data_np_float32.ndim == 1: # Mono to stereo
                audio_data_np_float32 = np.column_stack((audio_data_np_float32, audio_data_np_float32))
            elif audio_data_np_float32.ndim == 2 and audio_data_np_float32.shape[1] == 1: # Mono (column vector) to stereo
                audio_data_np_float32 = np.hstack((audio_data_np_float32, audio_data_np_float32))
            
            if not (audio_data_np_float32.ndim == 2 and audio_data_np_float32.shape[1] == 2):
                QMessageBox.critical(self, "Audio Format Error", f"Generated audio is not stereo (shape: {audio_data_np_float32.shape}).")
                self.test_step_raw_audio = None; return False
            
            # Convert to int16 bytes, applying target output amplitude if enabled
            amp_factor = self.prefs.target_output_amplitude if getattr(self.prefs, "apply_target_amplitude", True) else 1.0
            scaled = audio_data_np_float32 * amp_factor
            audio_data_scaled_int16 = (
                np.clip(scaled, -1.0, 1.0) * 32767
            ).astype(np.int16)
            self.test_step_raw_audio = audio_data_scaled_int16.tobytes()
            
            if not self.test_step_raw_audio:
                QMessageBox.critical(self, "Audio Generation Error", "Failed to convert audio to byte format.")
                return False

            # Setup QAudioFormat
            self.test_audio_format = QAudioFormat()
            self.test_audio_format.setCodec("audio/pcm")
            self.test_audio_format.setSampleRate(sample_rate)
            self.test_audio_format.setSampleSize(16) # For int16
            self.test_audio_format.setChannelCount(2) # Stereo
            self.test_audio_format.setByteOrder(QAudioFormat.LittleEndian) # Common
            self.test_audio_format.setSampleType(QAudioFormat.SignedInt) # For int16
            
            device_info = QAudioDeviceInfo.defaultOutputDevice()
            if not device_info.isFormatSupported(self.test_audio_format):
                QMessageBox.warning(self, "Audio Format Error", "Default audio output device does not support format for test playback.")
                self.test_audio_format = None; self.test_step_raw_audio = None; return False
            
            # Setup QAudioOutput
            if self.test_audio_output:
                self.test_audio_output.stop()
                try: self.test_audio_output.stateChanged.disconnect()
                except TypeError: pass 
                self.test_audio_output = None 
            self.test_audio_output = QAudioOutput(self.test_audio_format, self)
            self.test_audio_output.stateChanged.connect(self._handle_test_audio_state_change)
            
            # Setup QBuffer for audio data
            self.test_audio_io_device = QBuffer()
            self.test_audio_io_device.setData(self.test_step_raw_audio)
            self.test_audio_io_device.open(QIODevice.ReadOnly)
            
            # Calculate total duration for slider and label
            num_frames = len(self.test_step_raw_audio) // (self.test_audio_format.channelCount() * (self.test_audio_format.sampleSize() // 8))
            self.total_test_audio_duration_ms = (num_frames / sample_rate) * 1000

            self.test_step_time_slider.setRange(0, int(self.total_test_audio_duration_ms))
            self.test_step_time_slider.setValue(0)
            self._update_time_label(0, self.total_test_audio_duration_ms)
            return True
        except Exception as e:
            QMessageBox.critical(self, "Test Audio Error", f"Error generating/preparing test audio for step {step_index}: {e}")
            traceback.print_exc()
            self.test_step_raw_audio = None
            if self.test_audio_output: self.test_audio_output.stop()
            self.test_audio_output = None; self.test_audio_io_device = None
            return False

    @pyqtSlot()
    def on_reset_step_test(self):
        print("on_reset_step_test called")
        self.on_stop_step_test(clear_loaded_audio=True) 

        self.test_step_raw_audio = None
        self.current_test_step_index = -1
        self.total_test_audio_duration_ms = 0
        
        self.test_step_play_pause_button.setText("Play")
        self.test_step_time_slider.setRange(0, 1) 
        self.test_step_time_slider.setValue(0)
        self._update_time_label(0, 0)
        
        # After resetting, update label based on current tree selection
        current_selected_idx_tree = self.get_selected_step_index()
        if current_selected_idx_tree is not None and len(self.get_selected_step_indices()) == 1:
            try:
                step_data = self.track_data["steps"][current_selected_idx_tree]
                step_desc = step_data.get("description", "N/A")
                is_testable = len(step_data.get("voices", [])) > 0 and AUDIO_GENERATION_AVAILABLE
                short_desc = f"{step_desc[:30]}{'...' if len(step_desc) > 30 else ''}"
                if is_testable:
                    self.test_step_loaded_label.setText(f"Ready: {short_desc}")
                else:
                    self.test_step_loaded_label.setText(f"Info: {short_desc} (not testable)")
            except IndexError:
                self.test_step_loaded_label.setText("Error: Step not found.")
        else:
            self.test_step_loaded_label.setText("No step loaded for preview.")
        
        self._update_step_actions_state()


    @pyqtSlot(float)
    def on_test_duration_changed(self, value: float):
        """Update test preview duration ensuring it does not exceed step length."""
        step_idx = self.current_test_step_index
        if step_idx < 0:
            step_idx = self.get_selected_step_index()

        max_dur = float('inf')
        if step_idx is not None and 0 <= step_idx < len(self.track_data.get("steps", [])):
            try:
                step_dur = float(self.track_data["steps"][step_idx].get("duration", 0.0))
                if step_dur > 0.0:
                    max_dur = step_dur
            except (TypeError, ValueError):
                pass

        clamped = max(0.0, min(value, max_dur))
        if clamped != value:
            self.test_step_duration_spin.blockSignals(True)
            self.test_step_duration_spin.setValue(clamped)
            self.test_step_duration_spin.blockSignals(False)
        self.test_step_duration = clamped
        if hasattr(self, "prefs"):
            self.prefs.test_step_duration = clamped
            save_settings(self.prefs)


    @pyqtSlot()
    def on_play_pause_step_test(self):
        selected_step_idx_tree = self.get_selected_step_index() # Currently focused/selected in tree
        if selected_step_idx_tree is None:
            QMessageBox.warning(self, "Test Step", "Please select a step to test.")
            return

        # If a different step is selected in tree than what's loaded, or nothing is loaded, then load new.
        if self.current_test_step_index != selected_step_idx_tree or self.test_step_raw_audio is None:
            print(f"Play/Pause: New step ({selected_step_idx_tree}) or no audio. Current loaded: {self.current_test_step_index}")
            self.on_stop_step_test(clear_loaded_audio=True) # Fully reset before loading new
            
            step_desc_load = "Step"
            try:
                step_desc_load = self.track_data["steps"][selected_step_idx_tree].get("description", "N/A")
                short_desc_load = f"{step_desc_load[:25]}{'...' if len(step_desc_load) > 25 else ''}"
                self.test_step_loaded_label.setText(f"Loading: {short_desc_load}")
                # No processEvents(): generation no longer runs on this thread,
                # so the event loop reaches the repaint on its own. This was the
                # last place in the window that pumped events by hand.
            except IndexError:
                self.test_step_loaded_label.setText("Error: Step not found for loading.")
                self._update_step_actions_state(); return

            # Generation moves to a worker thread; playback resumes in
            # _on_step_preview_ready when it arrives. A five-minute step used
            # to be generated here, on the GUI thread, with the window frozen
            # for the duration.
            self._begin_step_preview(selected_step_idx_tree, short_desc_load)
            return

        self._play_pause_loaded_step()

    def _begin_step_preview(self, step_index, short_desc):
        """Start generating a step's audition audio off the GUI thread."""

        from src.audio.render_job import StepPreviewSnapshot
        from src.ui.render_job import StepPreviewJob

        try:
            step_data = self.track_data["steps"][step_index]
            global_settings = self.track_data["global_settings"]
        except (IndexError, KeyError):
            self.test_step_loaded_label.setText("Error: Step not found for loading.")
            self._update_step_actions_state()
            return

        self._normalize_voice_descriptions_for_phase_locking()

        step_duration = 0.0
        try:
            step_duration = float(step_data.get("duration", 0.0))
        except (TypeError, ValueError):
            step_duration = 0.0
        max_preview_duration_seconds = 300.0
        if step_duration > 0.0:
            test_duration = min(self.test_step_duration, step_duration, max_preview_duration_seconds)
        else:
            test_duration = min(self.test_step_duration, max_preview_duration_seconds)

        job = getattr(self, "_step_preview_job", None)
        if job is None:
            job = StepPreviewJob(self)
            job.finished.connect(self._on_step_preview_ready)
            self._step_preview_job = job

        self._pending_step_preview = (step_index, short_desc)
        self._update_step_actions_state()
        job.start(
            StepPreviewSnapshot.of(
                step_data,
                global_settings,
                test_duration,
                continuity_context=self._prepare_step_test_continuity_context(
                    step_index, global_settings
                ),
                step_index=step_index,
            )
        )

    def _on_step_preview_ready(self, outcome):
        """Install a finished step preview and start playing it."""

        pending = getattr(self, "_pending_step_preview", None)
        short_desc = pending[1] if pending else "step"
        self._pending_step_preview = None

        if outcome.cancelled:
            # Superseded by a newer selection; the newer one will report.
            return
        if not outcome.succeeded:
            self.test_step_loaded_label.setText(f"Failed to load: {short_desc}")
            self.current_test_step_index = -1
            self.test_step_raw_audio = None
            QMessageBox.critical(
                self,
                "Test Audio Error",
                outcome.error or "Failed to generate test audio for this step.",
            )
            self._update_step_actions_state()
            return

        sample_rate = int(outcome.sample_rate_hz)
        if not self._install_test_step_audio(outcome.audio, sample_rate, outcome.step_index):
            self.test_step_loaded_label.setText(f"Failed to load: {short_desc}")
            self.current_test_step_index = -1
            self.test_step_raw_audio = None
            self._update_step_actions_state()
            return

        self.current_test_step_index = outcome.step_index
        self._play_pause_loaded_step()

    def _play_pause_loaded_step(self):
        """Play, pause or resume the step whose audio is already loaded."""

        if not self.test_audio_output or not self.test_step_raw_audio:
            QMessageBox.critical(self, "Test Error", "Audio output not ready or no audio data.")
            self._update_step_actions_state(); return

        active_step_desc = "Step"
        if self.current_test_step_index != -1:
            try: active_step_desc = self.track_data["steps"][self.current_test_step_index].get("description", "N/A")
            except IndexError: pass
        short_active_desc = f"{active_step_desc[:25]}{'...' if len(active_step_desc) > 25 else ''}"

        if self.is_step_test_playing: # PAUSE action
            self.test_audio_output.suspend()
            self.test_audio_timer.stop()
            self.is_step_test_playing = False
            self.is_step_test_paused = True
            self.test_step_play_pause_button.setText("Play")
            self.test_step_loaded_label.setText(f"Paused: {short_active_desc}")
        else: # PLAY action 
            if self.test_audio_io_device.atEnd(): 
                self.test_audio_io_device.seek(0)
                self.test_step_time_slider.setValue(0)
            
            current_slider_pos_ms = self.test_step_time_slider.value()
            if self.test_audio_output.state() == QAudio.SuspendedState: 
                self.test_audio_output.resume()
            elif self.test_audio_output.state() == QAudio.StoppedState or self.test_audio_output.state() == QAudio.IdleState :
                if not self.test_audio_io_device.isOpen(): self.test_audio_io_device.open(QIODevice.ReadOnly)
                
                # Calculate byte position from slider milliseconds
                if self.test_audio_format and self.test_audio_format.sampleRate() > 0: # Check format is valid
                    sample_rate = self.test_audio_format.sampleRate()
                    channels = self.test_audio_format.channelCount()
                    bytes_per_sample_frame = channels * (self.test_audio_format.sampleSize() // 8)
                    if bytes_per_sample_frame > 0:
                        byte_position = int((current_slider_pos_ms / 1000.0) * sample_rate * bytes_per_sample_frame)
                        # Align to frame boundary
                        byte_position = (byte_position // bytes_per_sample_frame) * bytes_per_sample_frame
                        if byte_position >= self.test_audio_io_device.size():
                             byte_position = self.test_audio_io_device.size() - bytes_per_sample_frame if self.test_audio_io_device.size() > bytes_per_sample_frame else 0
                        if byte_position < 0: byte_position = 0
                        self.test_audio_io_device.seek(byte_position)
                    else:
                        self.test_audio_io_device.seek(0) # Fallback
                else:
                     self.test_audio_io_device.seek(0) # Fallback if format not ready

                self.test_audio_output.start(self.test_audio_io_device)
            
            self.test_audio_timer.start(100)
            self.is_step_test_playing = True
            self.is_step_test_paused = False
            self.test_step_play_pause_button.setText("Pause")
            self.test_step_loaded_label.setText(f"Playing: {short_active_desc}")
            
        self._update_step_actions_state()

    @pyqtSlot()
    def on_stop_step_test(self, clear_loaded_audio=False): 
        print(f"on_stop_step_test called, clear_loaded_audio={clear_loaded_audio}")
        if self.test_audio_output: self.test_audio_output.stop()
        # Do not seek here if just stopping, allow resume from current slider pos via play
        # if self.test_audio_io_device: self.test_audio_io_device.seek(0) 
        
        self.test_audio_timer.stop()
        self.is_step_test_playing = False
        self.is_step_test_paused = False
        self.test_step_play_pause_button.setText("Play")
        # Don't reset slider value on stop, only on full reset or end of playback.
        # self.test_step_time_slider.setValue(0) 

        if clear_loaded_audio:
            if self.test_audio_io_device: self.test_audio_io_device.seek(0) # Seek to 0 on full clear
            self.test_step_raw_audio = None
            self.current_test_step_index = -1
            self.total_test_audio_duration_ms = 0
            # Label will be set by on_reset_step_test or on_step_select after this
            self._update_time_label(0, 0)
            self.test_step_time_slider.setRange(0,1) 
            self.test_step_time_slider.setValue(0)
        elif self.test_step_raw_audio and self.current_test_step_index != -1:
            try:
                step_desc = self.track_data["steps"][self.current_test_step_index].get("description", "N/A")
                short_desc = f"{step_desc[:30]}{'...' if len(step_desc) > 30 else ''}"
                self.test_step_loaded_label.setText(f"Ready: {short_desc}")
                # Update time label to current slider position / total
                self._update_time_label(self.test_step_time_slider.value(), self.total_test_audio_duration_ms)
            except IndexError:
                self.test_step_loaded_label.setText("Error: Step data missing.")
                self._update_time_label(0, 0)
        else:
            self._update_time_label(0, self.total_test_audio_duration_ms if self.test_step_raw_audio else 0)
            if not clear_loaded_audio : # If not a full clear, but no audio was loaded
                 self.test_step_loaded_label.setText("No step loaded for preview.")


        self._update_step_actions_state()


    @pyqtSlot(int)
    def on_test_slider_moved(self, position_ms):
        if not self.test_step_raw_audio: return
        self._update_time_label(position_ms, self.total_test_audio_duration_ms)
        # No need to suspend here, on_test_slider_released will handle seek and resume if playing

    @pyqtSlot()
    def on_test_slider_released(self):
        if not self.test_audio_output or not self.test_audio_io_device or not self.test_step_raw_audio or not self.test_audio_format: return
        
        position_ms = self.test_step_time_slider.value()
        sample_rate = self.test_audio_format.sampleRate()
        channels = self.test_audio_format.channelCount()
        bytes_per_sample_frame = channels * (self.test_audio_format.sampleSize() // 8)

        if bytes_per_sample_frame == 0: return # Avoid division by zero

        byte_position = int((position_ms / 1000.0) * sample_rate * bytes_per_sample_frame)
        byte_position = (byte_position // bytes_per_sample_frame) * bytes_per_sample_frame # Align to frame
        
        if byte_position >= self.test_audio_io_device.size():
            byte_position = self.test_audio_io_device.size() - bytes_per_sample_frame
            if byte_position < 0: byte_position = 0
        
        self.test_audio_io_device.seek(byte_position)
        
        if self.is_step_test_playing: # If it was playing, stop current, then restart from new position
            self.test_audio_output.stop() # Stop to ensure buffer is flushed before restart
            self.test_audio_output.start(self.test_audio_io_device) # Restart from new position
            if not self.test_audio_timer.isActive(): self.test_audio_timer.start(100)
        elif self.is_step_test_paused: # If paused, just update position. Play will pick it up.
             pass # IO device position is set, resume will use it.
        
        self._update_time_label(position_ms, self.total_test_audio_duration_ms)


    def _update_test_audio_progress(self):
        if self.is_step_test_playing and self.test_audio_output and self.test_audio_format:
            if self.test_audio_output.state() == QAudio.ActiveState:
                # elapsed_ms based on bytes processed is more reliable than processedUSecs with seeks
                bytes_processed = self.test_audio_io_device.pos() # Current read position in bytes
                sample_rate = self.test_audio_format.sampleRate()
                bytes_per_frame = self.test_audio_format.channelCount() * (self.test_audio_format.sampleSize() // 8)
                
                if bytes_per_frame > 0 and sample_rate > 0:
                    current_ms = (bytes_processed / bytes_per_frame / sample_rate) * 1000
                    if not self.test_step_time_slider.isSliderDown():
                        self.test_step_time_slider.setValue(int(current_ms))
                    self._update_time_label(int(current_ms), self.total_test_audio_duration_ms)
        else: 
            self.test_audio_timer.stop()


    def _update_time_label(self, current_ms, total_ms): 
        current_s_total = current_ms // 1000
        total_s_total = total_ms // 1000
        current_minutes, current_seconds = divmod(current_s_total, 60)
        total_minutes, total_seconds = divmod(total_s_total, 60)
        # Display as SS.MS / SS.MS, to one decimal place (seconds.milliseconds)
        current_seconds_total = current_ms / 1000.0
        total_seconds_total = total_ms / 1000.0
        self.test_step_time_label.setText(f"{current_seconds_total:05.1f} / {total_seconds_total:05.1f}")


    def _handle_test_audio_state_change(self, state):
        if state == QAudio.IdleState: # Playback finished or stopped and buffer empty
            if self.is_step_test_playing and self.test_audio_io_device and self.test_audio_io_device.atEnd():
                # Audio finished playing naturally
                self.is_step_test_playing = False 
                self.is_step_test_paused = False
                self.test_step_play_pause_button.setText("Play")
                self.test_audio_timer.stop()
                
                self.test_step_time_slider.setValue(self.test_step_time_slider.maximum()) # Move slider to end
                self._update_time_label(self.total_test_audio_duration_ms, self.total_test_audio_duration_ms)
                
                if self.current_test_step_index != -1 and self.test_step_raw_audio:
                    try:
                        step_desc = self.track_data["steps"][self.current_test_step_index].get("description", "N/A")
                        short_desc = f"{step_desc[:30]}{'...' if len(step_desc) > 30 else ''}"
                        self.test_step_loaded_label.setText(f"Finished: {short_desc}")
                    except IndexError:
                        self.test_step_loaded_label.setText("Playback finished.")
                self._update_step_actions_state() 
        elif state == QAudio.StoppedState:
            if self.test_audio_output and self.test_audio_output.error() != QAudio.NoError:
                QMessageBox.warning(self, "Audio Playback Error", f"Audio error: {self.test_audio_output.error()}")
                self.on_reset_step_test() # Full reset on error
        self._update_step_actions_state() # Update button states on any state change

    # --- History Management ---
    def _push_history_state(self):
        # Trim forward history if undo was used
        if self.history_index < len(self.history) - 1:
            self.history = self.history[: self.history_index + 1]
        self.history.append(copy.deepcopy(self.track_data))
        self.history_index += 1
        self._update_undo_redo_actions_state()

    def undo(self):
        if self.history_index > 0:
            self.history_index -= 1
            self.track_data = copy.deepcopy(self.history[self.history_index])
            self.refresh_steps_tree()
            self._update_undo_redo_actions_state()

    def redo(self):
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            self.track_data = copy.deepcopy(self.history[self.history_index])
            self.refresh_steps_tree()
            self._update_undo_redo_actions_state()

    def _update_undo_redo_actions_state(self):
        if hasattr(self, 'undo_act'):
            self.undo_act.setEnabled(self.history_index > 0)
        if hasattr(self, 'redo_act'):
            self.redo_act.setEnabled(self.history_index < len(self.history) - 1)

    # --- Utility Methods ---
    def get_selected_step_index(self):
        indexes = self.steps_tree.selectionModel().selectedRows()
        if indexes:
            return indexes[0].row()
        return None

    def get_selected_step_indices(self):
        indexes = self.steps_tree.selectionModel().selectedRows()
        return sorted({idx.row() for idx in indexes})

    def get_selected_voice_index(self):
        indexes = self.voices_tree.selectionModel().selectedRows()
        if indexes:
            return indexes[0].row()
        return None

    def get_selected_voice_indices(self):
        indexes = self.voices_tree.selectionModel().selectedRows()
        return sorted({idx.row() for idx in indexes})

    def get_selected_clip_index(self):
        current_item = self.clips_tree.currentItem()
        if current_item:
            return current_item.data(0, Qt.UserRole)
        return None

    def get_selected_clip_indices(self):
        selected_items = self.clips_tree.selectedItems()
        indices = []
        for item in selected_items:
            data = item.data(0, Qt.UserRole)
            if data is not None:
                indices.append(int(data))
        return sorted(indices)

    # --- autosave and crash recovery ---------------------------------------

    def _write_recovery_snapshot(self, reason: str = "autosave") -> bool:
        """Take a snapshot of the working track. Never raises into the UI."""

        try:
            self._recovery.save(self.track_data, reason=reason)
            return True
        except OSError as error:
            # A snapshot that cannot be written is worth one status line, not a
            # modal dialog interrupting whatever the user was doing.
            print(f"Could not write a recovery snapshot: {error}")
            return False

    def _offer_recovery(self, filepath: str) -> bool:
        """Offer a snapshot newer than the file just opened. True if restored."""

        self._recovery.project_path = Path(filepath)
        snapshot = self._recovery.offer()
        if snapshot is None:
            return False

        choice = QMessageBox.question(
            self,
            "Recover unsaved work?",
            f"{snapshot.summary()}\n\nThis track was not saved before the "
            "application closed. Recover that work, or open the saved file as "
            "it is?\n\nRecovering does not overwrite the saved file until you "
            "save.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if choice != QMessageBox.Yes:
            # A declined snapshot is deleted: offering it again on every launch
            # teaches people to dismiss the prompt without reading it.
            self._recovery.discard()
            return False

        payload = dict(snapshot.payload)
        if not isinstance(payload.get("steps"), list):
            QMessageBox.warning(
                self, "Recovery failed", "That snapshot does not contain a track."
            )
            return False
        self.track_data = payload
        self.refresh_steps_tree()
        self.refresh_clips_tree()
        self._update_ui_from_global_settings()
        return True

    def closeEvent(self, event):
        # A render thread outliving the window it reports to is how a close
        # turns into a crash, so ask before closing and then actually wait.
        manager = getattr(self, "_render_jobs", None)
        if manager is not None and manager.busy:
            reply = QMessageBox.question(
                self,
                "Render in progress",
                f"{manager.active_count} render(s) still running. Closing will "
                "cancel them and no partial file will be kept.\n\nClose anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            manager.cancel_all()
            if not manager.wait_for_idle(30_000):
                print("Render threads did not stop within 30 s; closing regardless.")

        # A step preview cannot be interrupted part-way, but it can be told to
        # discard its result, and it must be waited for: a thread outliving the
        # window it reports to is how a close becomes a crash.
        preview = getattr(self, "_step_preview_job", None)
        if preview is not None and preview.busy:
            preview.cancel()
            if not preview.wait_for_idle(30_000):
                print("Step preview did not stop within 30 s; closing regardless.")

        if self.test_audio_output:
            self.test_audio_output.stop()
        if self.is_clip_playing:
            self._stop_clip_playback()
        self._autosave_timer.stop()
        super().closeEvent(event)

# --- Run the Application ---
if __name__ == "__main__":

    app = QApplication(sys.argv)
    prefs = load_settings()
    if prefs.font_family or prefs.font_size:
        font = QFont(prefs.font_family or app.font().family(), prefs.font_size)
        app.setFont(font)
    apply_theme(app, prefs.theme)
    app.setStyle("Fusion")

    window = TrackEditorApp(prefs)
    window.show()
    sys.exit(app.exec_())
