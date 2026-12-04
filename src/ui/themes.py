from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QPalette, QColor
from dataclasses import dataclass

@dataclass
class Theme:
    palette_func: callable
    stylesheet: str = ""

def dark_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(0, 0, 0))
    palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
    return palette

# Style sheet ensuring editable widgets use white text in the dark theme
GLOBAL_STYLE_SHEET_DARK = """



QTreeWidget {
    color: #ffffff;
}

/* Fix for inputs in Dark theme to prevent white-on-white */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #333337;
    border: 1px solid #555555;
    color: #ffffff;
    selection-background-color: #2a82da;
}

QComboBox::drop-down {
    border: none;
}

QTableView, QListView {
    background-color: #252526;
    color: #ffffff;
    alternate-background-color: #2d2d30;
}

/* --- Cards (Dark) --- */
#control_panel, #editor_panel {
    background-color: #252526;
    border: 1px solid #3e3e42;
    border-radius: 8px;
}

QLabel#panel_header {
    font-size: 11pt;
    font-weight: bold;
    color: #ffffff;
    padding-bottom: 8px;
    border-bottom: 1px solid #3e3e42;
    margin-bottom: 8px;
}

QLabel#column_header {
    font-size: 10pt;
    font-weight: bold;
    color: #cccccc;
}

QPushButton#preset_button {
    background-color: #333337;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 4px 8px;
    color: #ffffff;
}

QPushButton#preset_button:hover {
    border-color: #2a82da;
}

/* Vertical Slider (Dark) */
QSlider::groove:vertical {
    border: 1px solid #555555;
    width: 6px;
    background: #333337;
    border-radius: 3px;
}

QSlider::handle:vertical {
    background: #cccccc;
    border: 1px solid #999999;
    height: 12px;
    width: 12px;
    margin: 0 -3px;
    border-radius: 6px;
}

QSlider::handle:vertical:hover {
    background: #ffffff;
}

QPushButton[class="primary"] {
    background-color: #2a82da;
    border: 1px solid #2a82da;
    color: #ffffff;
    font-weight: bold;
}
QPushButton[class="primary"]:hover {
    background-color: #5a9ce6;
}

QPushButton[class="destructive"] {
    background-color: #333333;
    border: 1px solid #cc0000;
    color: #cc0000;
}
QPushButton[class="destructive"]:hover {
    background-color: #cc0000;
    color: #ffffff;
}

"""
    
# Green cymatic theme derived from the example in README
GLOBAL_STYLE_SHEET_GREEN = """
/* Base Widget Styling */
QWidget {
    font-size: 10pt;
    background-color: #0a0a0a;
    color: #00ffaa;
    font-family: 'Consolas', 'Courier New', monospace;
}

/* Group Boxes */
QGroupBox {
    background-color: #1a1a1a;
    border: 1px solid rgba(0, 255, 136, 0.4);
    border-radius: 4px;
    margin-top: 8px;
    padding-top: 8px;
}

QGroupBox::title {
    color: #00ffaa;
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 3px 0 3px;
    background-color: #1a1a1a;
}

/* Push Buttons */
QPushButton {
    background-color: rgba(0, 255, 136, 0.25);
    border: 1px solid #00ff88;
    color: #00ffaa;
    padding: 4px 12px;
    border-radius: 4px;
    font-weight: bold;
}

QPushButton:hover {
    background-color: rgba(0, 255, 136, 0.4);
    border: 1px solid #00ffcc;

}

QPushButton:pressed {
    background-color: rgba(0, 255, 136, 0.6);
}

QPushButton:disabled {
    background-color: rgba(0, 136, 68, 0.2);
    border: 1px solid rgba(0, 255, 136, 0.2);
    color: rgba(0, 255, 136, 0.5);
}

/* Column Headers */
QHeaderView::section {
    background-color: #000000;
    color: #00ffaa;
}

QLineEdit, QComboBox, QSlider {
    background-color: #202020;
    border: 1px solid #555555;
    color: #ffffff;     /* use white text */
}

/* --- Cards (Green) --- */
#control_panel, #editor_panel {
    background-color: #0f0f0f;
    border: 1px solid rgba(0, 255, 136, 0.3);
    border-radius: 8px;
}

QLabel#panel_header {
    font-size: 11pt;
    font-weight: bold;
    color: #00ffaa;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(0, 255, 136, 0.3);
    margin-bottom: 8px;
}

QLabel#column_header {
    font-size: 10pt;
    font-weight: bold;
    color: #00ffaa;
}

QPushButton#preset_button {
    background-color: rgba(0, 255, 136, 0.15);
    border: 1px solid rgba(0, 255, 136, 0.4);
    border-radius: 4px;
    padding: 4px 8px;
    color: #00ffaa;
}

QPushButton#preset_button:hover {
    background-color: rgba(0, 255, 136, 0.25);
    border-color: #00ffcc;
}

/* Vertical Slider (Green) */
QSlider::groove:vertical {
    border: 1px solid rgba(0, 255, 136, 0.4);
    width: 6px;
    background: #1a1a1a;
    border-radius: 3px;
}

QSlider::handle:vertical {
    background: #00ffaa;
    border: 1px solid #00ff88;
    height: 12px;
    width: 12px;
    margin: 0 -3px;
    border-radius: 6px;
}

QSlider::handle:vertical:hover {
    background: #00ffcc;
}

QPushButton[class="primary"] {
    background-color: rgba(0, 255, 136, 0.3);
    border: 1px solid #00ffaa;
    color: #00ffaa;
    font-weight: bold;
}
QPushButton[class="primary"]:hover {
    background-color: rgba(0, 255, 136, 0.5);
    color: #ffffff;
}

QPushButton[class="destructive"] {
    background-color: rgba(255, 50, 50, 0.1);
    border: 1px solid #ff3333;
    color: #ff3333;
}
QPushButton[class="destructive"]:hover {
    background-color: rgba(255, 50, 50, 0.4);
    color: #ffffff;
}
"""

# Light blue theme with a neutral light palette and blue highlights
GLOBAL_STYLE_SHEET_LIGHT_BLUE = """
QWidget {
    color: #000000;
}
QTreeWidget {
    color: #000000;
}
QLineEdit, QComboBox, QSlider {
    background-color: #ffffff;
    border: 1px solid #a0a0a0;
    color: #000000;
}

/* --- Cards (Light Blue) --- */
#control_panel, #editor_panel {
    background-color: #f5f9ff;
    border: 1px solid #cce0ff;
    border-radius: 8px;
}

QLabel#panel_header {
    font-size: 11pt;
    font-weight: bold;
    color: #0066cc;
    padding-bottom: 8px;
    border-bottom: 1px solid #cce0ff;
    margin-bottom: 8px;
}

QLabel#column_header {
    font-size: 10pt;
    font-weight: bold;
    color: #0066cc;
}

QPushButton#preset_button {
    background-color: #ffffff;
    border: 1px solid #0078d7;
    border-radius: 4px;
    padding: 4px 8px;
    color: #0066cc;
}

QPushButton#preset_button:hover {
    background-color: #e6f2ff;
}

/* Vertical Slider (Light Blue) */
QSlider::groove:vertical {
    border: 1px solid #a0a0a0;
    width: 6px;
    background: #ffffff;
    border-radius: 3px;
}

QSlider::handle:vertical {
    background: #0078d7;
    border: 1px solid #0066cc;
    height: 12px;
    width: 12px;
    margin: 0 -3px;
    border-radius: 6px;
}

QSlider::handle:vertical:hover {
    background: #1084e3;
}

QPushButton[class="primary"] {
    background-color: #0078d7;
    border: 1px solid #0078d7;
    color: #ffffff;
    font-weight: bold;
}
QPushButton[class="primary"]:hover {
    background-color: #1084e3;
}

QPushButton[class="destructive"] {
    background-color: #ffffff;
    border: 1px solid #d93025;
    color: #d93025;
}
QPushButton[class="destructive"]:hover {
    background-color: #d93025;
    color: #ffffff;
}
"""

# Material theme with teal and orange accents
GLOBAL_STYLE_SHEET_MATERIAL = """
QWidget {
    color: #212121;
}
QTreeWidget {
    color: #212121;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #d0d0d0;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 8px;
    padding-left: 8px;
    padding-right: 8px;

}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 4px 0 4px;
}
QPushButton {
    background-color: #009688;
    border: none;
    color: white;
    padding: 6px 16px;
    border-radius: 4px;
}
QPushButton:hover {
    background-color: #26a69a;
}
QPushButton:pressed {
    background-color: #00796b;
}
QLineEdit, QComboBox, QSlider {
    background-color: #ffffff;
    border: 1px solid #bdbdbd;
    color: #212121;
    border-radius: 4px;
}

/* --- Cards (Material) --- */
#control_panel, #editor_panel {
    background-color: #ffffff;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    /* Material card shadow simulation via border/margin */
    border-bottom: 2px solid #d0d0d0;
}

QLabel#panel_header {
    font-size: 11pt;
    font-weight: bold;
    color: #009688;
    padding-bottom: 8px;
    border-bottom: 1px solid #e0e0e0;
    margin-bottom: 8px;
}

QLabel#column_header {
    font-size: 10pt;
    font-weight: bold;
    color: #009688;
}

QPushButton#preset_button {
    background-color: #ffffff;
    border: 1px solid #009688;
    border-radius: 4px;
    padding: 4px 8px;
    color: #009688;
}

QPushButton#preset_button:hover {
    background-color: #e0f2f1;
}

/* Vertical Slider (Material) */
QSlider::groove:vertical {
    border: 1px solid #bdbdbd;
    width: 6px;
    background: #ffffff;
    border-radius: 3px;
}

QSlider::handle:vertical {
    background: #009688;
    border: 1px solid #00796b;
    height: 12px;
    width: 12px;
    margin: 0 -3px;
    border-radius: 6px;
}

QSlider::handle:vertical:hover {
    background: #26a69a;
}

QPushButton[class="primary"] {
    background-color: #009688;
    border: none;
    color: #ffffff;
    font-weight: bold;
    border-radius: 4px;
    padding: 6px 16px;
}
QPushButton[class="primary"]:hover {
    background-color: #26a69a;
}

QPushButton[class="destructive"] {
    background-color: #ffffff;
    border: 1px solid #d32f2f;
    color: #d32f2f;
    border-radius: 4px;
    padding: 6px 16px;
}
QPushButton[class="destructive"]:hover {
    background-color: #d32f2f;
    color: #ffffff;
}
"""

# --- Modern Dark / Studio Dark Theme ---
# Color Palette: #121417 (deep dark), #1B1F24 (panels), #2DD4BF (primary cyan)
GLOBAL_STYLE_SHEET_MODERN_DARK = """
/* Global Reset & Base */
QMainWindow, QDialog {
    background-color: #121417;
    color: #E6EDF3;
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 10pt;
}

QWidget {
    background-color: #121417;
    color: #E6EDF3;
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 10pt;
}

QLabel {
    background-color: transparent;
    color: #E6EDF3;
}

QMenuBar {
    background-color: #121417;
    color: #E6EDF3;
    border-bottom: 1px solid #2A3038;
    padding: 2px 4px;
}
QMenuBar::item {
    background: transparent;
    padding: 4px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #23282F;
    color: #FFFFFF;
}
QMenu {
    background-color: #1B1F24;
    color: #E6EDF3;
    border: 1px solid #2A3038;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: rgba(45, 212, 191, 0.18);
    color: #FFFFFF;
}
QMenu::separator {
    height: 1px;
    background: #2A3038;
    margin: 4px 8px;
}

QToolBar {
    background-color: #15181C;
    border: none;
    border-bottom: 1px solid #2A3038;
    spacing: 4px;
    padding: 3px 6px;
}
QToolButton {
    background-color: transparent;
    color: #E6EDF3;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 8px;
}
QToolButton:hover {
    background-color: #23282F;
    border-color: #3B424C;
}
QToolButton:checked, QToolButton:pressed {
    background-color: rgba(45, 212, 191, 0.15);
    border-color: #2DD4BF;
    color: #FFFFFF;
}

QStatusBar {
    background-color: #15181C;
    color: #9DA7B3;
    border-top: 1px solid #2A3038;
    font-size: 9pt;
}
QStatusBar::item {
    border: none;
}

/* Panel Containers */
QGroupBox {
    background-color: #1B1F24;
    border: 1px solid #2A3038;
    border-radius: 6px;
    margin-top: 12px;
    padding: 10px 10px 8px 10px;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: #C9D1D9;
    background-color: #121417;
}

/* Transport & Studio Cards */
QFrame#transportBar {
    background-color: #15181C;
    border: 1px solid #2A3038;
    border-radius: 6px;
}
QFrame#studioCard, QWidget#studioCard {
    background-color: #1B1F24;
    border: 1px solid #2A3038;
    border-radius: 6px;
}
QLabel#sectionTitle {
    color: #C9D1D9;
    font-weight: bold;
    font-size: 9.5pt;
    letter-spacing: 0.5px;
}
QLabel#mutedLabel {
    color: #8B949E;
    font-size: 9pt;
}
QLabel#monoTimeLabel {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 10.5pt;
    color: #E6EDF3;
    background-color: transparent;
}

/* Collapsible Section Header */
QToolButton#collapsibleToggle {
    background-color: #1F242A;
    color: #E6EDF3;
    border: 1px solid #2A3038;
    border-radius: 4px;
    padding: 5px 8px;
    font-weight: bold;
    text-align: left;
}
QToolButton#collapsibleToggle:hover {
    border-color: #2DD4BF;
    background-color: #23282F;
}

/* Common Input Widgets */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #0E1013;
    color: #FFFFFF;
    border: 1px solid #2A3038;
    border-radius: 4px;
    padding: 4px 8px;
    selection-background-color: rgba(45, 212, 191, 0.35);
    selection-color: #FFFFFF;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #2DD4BF;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background-color: #15181C;
    color: #6E7681;
    border-color: #21262D;
}

/* Numeric alignment & font */
QSpinBox, QDoubleSpinBox {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 10pt;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: none;
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}
QComboBox QAbstractItemView {
    background-color: #1B1F24;
    color: #E6EDF3;
    border: 1px solid #2A3038;
    selection-background-color: rgba(45, 212, 191, 0.22);
    selection-color: #FFFFFF;
}

QCheckBox {
    background-color: transparent;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #3B424C;
    background-color: #0E1013;
}
QCheckBox::indicator:checked {
    background-color: #008D80;
    border-color: #2DD4BF;
}
QCheckBox::indicator:hover {
    border-color: #2DD4BF;
}

/* Sliders */
QSlider {
    background-color: transparent;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #2A3038;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #2DD4BF;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #2DD4BF;
    border: 1px solid #2DD4BF;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSlider::handle:horizontal:hover {
    background: #5EEAD4;
    border-color: #5EEAD4;
}

/* Unified Lists & Tables */
QListWidget, QListView, QTableWidget, QTableView, QTreeView, QTreeWidget {
    background-color: #15181C;
    border: 1px solid #2A3038;
    border-radius: 4px;
    color: #E6EDF3;
    gridline-color: #1F242A;
    alternate-background-color: #181C21;
    selection-background-color: rgba(45, 212, 191, 0.15);
    selection-color: #FFFFFF;
    outline: 0;
}
QListWidget::item, QTableWidget::item, QTreeView::item, QTreeWidget::item {
    padding: 4px 6px;
    border-left: 3px solid transparent;
}
QListWidget::item:selected, QTableWidget::item:selected,
QTreeView::item:selected, QTreeWidget::item:selected {
    background-color: rgba(45, 212, 191, 0.15);
    border-left: 3px solid #2DD4BF;
    color: #FFFFFF;
}
QListWidget::item:hover, QTreeView::item:hover, QTreeWidget::item:hover {
    background-color: rgba(255, 255, 255, 0.04);
}

QHeaderView::section {
    background-color: #1B1F24;
    color: #9DA7B3;
    padding: 5px 8px;
    border: none;
    border-right: 1px solid #2A3038;
    border-bottom: 1px solid #2A3038;
    font-weight: bold;
    font-size: 9pt;
}

/* Interactive Buttons */
QPushButton {
    background-color: #23282F;
    border: 1px solid #3B424C;
    border-radius: 4px;
    padding: 5px 12px;
    color: #E6EDF3;
}
QPushButton:hover {
    background-color: #2F353E;
    border-color: #4D5663;
}
QPushButton:pressed {
    background-color: #1B1F24;
    border-color: #2DD4BF;
}
QPushButton:disabled {
    background-color: #1A1E24;
    color: #5C6470;
    border-color: #262C34;
}
QPushButton#primaryAction {
    background-color: #008D80;
    border: 1px solid #2DD4BF;
    color: #FFFFFF;
    font-weight: bold;
    padding: 6px 14px;
}
QPushButton#primaryAction:hover {
    background-color: #00A99A;
    border-color: #5EEAD4;
}
QPushButton#primaryAction:pressed {
    background-color: #007368;
}
QPushButton#primaryAction:disabled {
    background-color: #1C3A38;
    border-color: #2A5652;
    color: #7FA8A4;
}
QPushButton#toolAction {
    background-color: transparent;
    border: 1px solid transparent;
    padding: 4px 8px;
    color: #C9D1D9;
    min-width: 0px;
}
QPushButton#toolAction:hover {
    background-color: #23282F;
    border-color: #3B424C;
    border-radius: 4px;
    color: #FFFFFF;
}
QPushButton#toolAction:pressed {
    background-color: rgba(45, 212, 191, 0.15);
    border-color: #2DD4BF;
}
QPushButton#toolAction:disabled {
    color: #525965;
    background-color: transparent;
    border-color: transparent;
}

/* Scrollbars */
QScrollBar:vertical {
    border: none;
    background: #121417;
    width: 10px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #2F353E;
    min-height: 24px;
    border-radius: 5px;
    margin: 2px;
}
QScrollBar::handle:vertical:hover {
    background: #47505C;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    border: none;
    background: #121417;
    height: 10px;
    margin: 0px;
}
QScrollBar::handle:horizontal {
    background: #2F353E;
    min-width: 24px;
    border-radius: 5px;
    margin: 2px;
}
QScrollBar::handle:horizontal:hover {
    background: #47505C;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

/* Scroll Area */
QScrollArea {
    background-color: transparent;
    border: none;
}

/* Splitter */
QSplitter::handle {
    background-color: #2A3038;
}
QSplitter::handle:horizontal {
    width: 2px;
}
QSplitter::handle:vertical {
    height: 2px;
}
QSplitter::handle:hover {
    background-color: #2DD4BF;
}

/* Progress Bar */
QProgressBar {
    border: 1px solid #2A3038;
    border-radius: 4px;
    text-align: center;
    background-color: #15181C;
    color: #E6EDF3;
    height: 14px;
    font-size: 8.5pt;
}
QProgressBar::chunk {
    background-color: #2DD4BF;
    border-radius: 3px;
}

/* Tab Widget */
QTabWidget::pane {
    border: 1px solid #2A3038;
    border-radius: 4px;
    background-color: #1B1F24;
    top: -1px;
}
QTabBar::tab {
    background: #15181C;
    border: 1px solid #2A3038;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 6px 12px;
    margin-right: 2px;
    color: #8B949E;
}
QTabBar::tab:selected {
    background: #1B1F24;
    border-top: 2px solid #2DD4BF;
    color: #FFFFFF;
    font-weight: bold;
}
QTabBar::tab:hover:!selected {
    background: #23282F;
    color: #E6EDF3;
}
QTabBar::tab:disabled {
    color: #4D5562;
    background: #121417;
}

/* --- Modern Cards (Session Builder compatibility) --- */
#control_panel, #editor_panel {
    background-color: #1B1F24;
    border: 1px solid #2A3038;
    border-radius: 8px;
}

QLabel#panel_header {
    font-size: 11pt;
    font-weight: bold;
    color: #2DD4BF;
    padding-bottom: 8px;
    border-bottom: 1px solid #2A3038;
    margin-bottom: 8px;
}

QLabel#column_header {
    font-size: 10pt;
    font-weight: bold;
    color: #E6EDF3;
}

QPushButton#preset_button {
    background-color: #23282F;
    border: 1px solid #2A3038;
    border-radius: 4px;
    padding: 4px 8px;
    color: #E6EDF3;
}
QPushButton#preset_button:hover {
    border-color: #2DD4BF;
}

/* Vertical Sliders in Step Details */
QSlider::groove:vertical {
    border: 1px solid #2A3038;
    width: 6px;
    background: #15181C;
    border-radius: 3px;
}
QSlider::handle:vertical {
    background: #2DD4BF;
    border: 1px solid #2DD4BF;
    height: 14px;
    width: 14px;
    margin: 0 -4px;
    border-radius: 7px;
}
QSlider::handle:vertical:hover {
    background: #5EEAD4;
}

/* Primary Action Buttons (class selector compatibility) */
QPushButton[class="primary"] {
    background-color: #008D80;
    border: 1px solid #2DD4BF;
    color: #FFFFFF;
    font-weight: bold;
}
QPushButton[class="primary"]:hover {
    background-color: #00A99A;
    border-color: #5EEAD4;
}
QPushButton[class="primary"]:pressed {
    background-color: #007368;
}

/* Destructive Action Buttons */
QPushButton[class="destructive"] {
    background-color: #23282F;
    border: 1px solid #E5534B;
    color: #F47067;
}
QPushButton[class="destructive"]:hover {
    background-color: #C93C37;
    color: #FFFFFF;
}
"""

def green_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(0x0a, 0x0a, 0x0a))
    palette.setColor(QPalette.WindowText, QColor(0x00, 0xff, 0xaa))
    palette.setColor(QPalette.Base, QColor(0x1a, 0x1a, 0x1a))
    palette.setColor(QPalette.AlternateBase, QColor(0x15, 0x20, 0x15))
    palette.setColor(QPalette.Text, QColor(0x00, 0xff, 0xaa))
    palette.setColor(QPalette.Button, QColor(0x00, 0x88, 0x44, 0x60))
    palette.setColor(QPalette.ButtonText, QColor(0x00, 0xff, 0xaa))
    palette.setColor(QPalette.Highlight, QColor(0x00, 0xff, 0x88, 0xaa))
    palette.setColor(QPalette.HighlightedText, QColor(0xff, 0xff, 0xff))
    palette.setColor(QPalette.Link, QColor(0x00, 0xff, 0xcc))
    return palette

def light_blue_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 248, 255))
    palette.setColor(QPalette.WindowText, QColor(0, 0, 0))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(230, 240, 250))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 220))
    palette.setColor(QPalette.ToolTipText, QColor(0, 0, 0))
    palette.setColor(QPalette.Text, QColor(0, 0, 0))
    palette.setColor(QPalette.Button, QColor(225, 238, 255))
    palette.setColor(QPalette.ButtonText, QColor(0, 0, 0))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Link, QColor(0, 122, 204))
    palette.setColor(QPalette.Highlight, QColor(0, 120, 215))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    return palette

def material_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(250, 250, 250))
    palette.setColor(QPalette.WindowText, QColor(33, 33, 33))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(245, 245, 245))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 220))
    palette.setColor(QPalette.ToolTipText, QColor(33, 33, 33))
    palette.setColor(QPalette.Text, QColor(33, 33, 33))
    palette.setColor(QPalette.Button, QColor(238, 238, 238))
    palette.setColor(QPalette.ButtonText, QColor(33, 33, 33))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Link, QColor(0, 150, 136))
    palette.setColor(QPalette.Highlight, QColor(255, 87, 34))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    return palette

def modern_dark_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(0x12, 0x14, 0x17))
    palette.setColor(QPalette.WindowText, QColor(0xE6, 0xED, 0xF3))
    palette.setColor(QPalette.Base, QColor(0x15, 0x18, 0x1C))
    palette.setColor(QPalette.AlternateBase, QColor(0x1B, 0x1F, 0x24))
    palette.setColor(QPalette.ToolTipBase, QColor(0x1B, 0x1F, 0x24))
    palette.setColor(QPalette.ToolTipText, QColor(0xE6, 0xED, 0xF3))
    palette.setColor(QPalette.Text, QColor(0xE6, 0xED, 0xF3))
    palette.setColor(QPalette.Button, QColor(0x23, 0x28, 0x2F))
    palette.setColor(QPalette.ButtonText, QColor(0xE6, 0xED, 0xF3))
    palette.setColor(QPalette.BrightText, QColor(0xF4, 0x70, 0x67))
    palette.setColor(QPalette.Link, QColor(0x2D, 0xD4, 0xBF))
    palette.setColor(QPalette.Highlight, QColor(0x00, 0x8D, 0x80))
    palette.setColor(QPalette.HighlightedText, QColor(0xFF, 0xFF, 0xFF))
    return palette

THEMES = {
    "Modern Dark": Theme(modern_dark_palette, GLOBAL_STYLE_SHEET_MODERN_DARK),
    "Studio Dark": Theme(modern_dark_palette, GLOBAL_STYLE_SHEET_MODERN_DARK),
    "Dark": Theme(dark_palette, GLOBAL_STYLE_SHEET_DARK),
    "Green": Theme(green_palette, GLOBAL_STYLE_SHEET_GREEN),
    "light-blue": Theme(light_blue_palette, GLOBAL_STYLE_SHEET_LIGHT_BLUE),
    "Material": Theme(material_palette, GLOBAL_STYLE_SHEET_MATERIAL),
}

def apply_theme(app: QApplication, name: str):
    theme = THEMES.get(name)
    if not theme:
        # Fallback to Modern Dark if theme not found
        theme = THEMES["Modern Dark"]
    
    palette = theme.palette_func()
    app.setPalette(palette)
    app.setStyleSheet(theme.stylesheet)
