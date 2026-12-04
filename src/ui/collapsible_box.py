from PyQt5.QtWidgets import QWidget, QToolButton, QVBoxLayout, QSizePolicy, QFrame
from PyQt5.QtCore import Qt


class CollapsibleBox(QWidget):
    """A studio-styled collapsible container with a toggle header."""

    def __init__(self, title: str = "", parent: QWidget = None, expanded: bool = True):
        super().__init__(parent)

        self.toggle_button = QToolButton(text=title, checkable=True, checked=expanded)
        self.toggle_button.setObjectName("collapsibleToggle")
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggle_button.clicked.connect(self._on_toggled)

        self.content_area = QFrame()
        self.content_area.setObjectName("studioCard")
        self.content_area.setVisible(expanded)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self._layout.addWidget(self.toggle_button)
        self._layout.addWidget(self.content_area)

    def _on_toggled(self, checked: bool):
        self.toggle_button.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self.content_area.setVisible(checked)

    def setExpanded(self, expanded: bool):
        self.toggle_button.setChecked(bool(expanded))
        self._on_toggled(bool(expanded))

    def isExpanded(self) -> bool:
        return self.toggle_button.isChecked()

    def setContentLayout(self, layout):
        """Set the layout that holds the collapsible content."""
        self.content_area.setLayout(layout)
