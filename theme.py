"""Monochrome desktop palette. Camera and portrait pixels keep their colors."""

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication


# Shared by the Qt palette, hand-painted icons and the camera letterbox.
INK = "#111111"
PAPER = "#f4f4f4"
VIEWPORT = "#090909"
ICON_TILE = "#242424"
ICON_STROKE = "#d4d4d4"
DISABLED = "#8d8d8d"


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    palette = app.palette()
    role = QPalette.ColorRole
    colors = {
        role.Window: INK,
        role.WindowText: PAPER,
        role.Base: VIEWPORT,
        role.AlternateBase: "#1b1b1b",
        role.Text: PAPER,
        role.Button: "#272727",
        role.ButtonText: PAPER,
        role.Light: "#565656",
        role.Midlight: "#404040",
        role.Mid: "#343434",
        role.Dark: "#181818",
        role.Shadow: "#000000",
        role.BrightText: "#ffffff",
        role.Highlight: PAPER,
        role.HighlightedText: INK,
        role.ToolTipBase: "#272727",
        role.ToolTipText: PAPER,
        role.PlaceholderText: "#ababab",
        role.Link: "#ffffff",
        role.LinkVisited: "#cccccc",
    }
    if hasattr(role, "Accent"):
        colors[role.Accent] = PAPER
    for key, color in colors.items():
        palette.setColor(key, QColor(color))
    for key in (role.Text, role.WindowText, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, key, QColor(DISABLED))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


STYLESHEET = """
QWidget#workspace { background: #111111; }
QLabel { background: transparent; }
QFrame#card {
    background: #1b1b1b;
    border: 1px solid #353535;
    border-radius: 12px;
}
QFrame#viewport {
    background: #090909;
    border: 1px solid #343434;
    border-radius: 8px;
}
QLabel#appTitle { font-size: 26px; font-weight: 700; }
QLabel#sectionTitle { font-size: 15px; font-weight: 700; }
QLabel#fieldLabel { font-size: 12px; font-weight: 600; color: #c6c6c6; }
QLabel#emptyTitle { font-size: 15px; font-weight: 600; }
QLabel#secondary { color: #ababab; }
QLabel#referenceReady { color: #e1e1e1; font-weight: 600; }
QLabel#referenceError {
    color: #ffffff;
    border-left: 2px solid #eeeeee;
    padding-left: 6px;
    font-weight: 600;
}
QLabel#referenceThumbnail {
    background: #101010;
    border: 1px solid #454545;
    border-radius: 8px;
    color: #aaaaaa;
    font-size: 18px;
}
QLabel#previewBadge, QLabel#cameraStatus {
    background: #282828;
    border: 1px solid #414141;
    border-radius: 7px;
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 600;
    color: #d5d5d5;
}
QLabel#cameraStatus { padding: 5px 10px; }
QLabel#cameraStatus[state="Live"] {
    background: #f4f4f4;
    border-color: #ffffff;
    color: #111111;
}
QLabel#cameraStatus[state="Starting"] {
    background: #383838;
    border: 1px dashed #b0b0b0;
    color: #ffffff;
}
QLabel#cameraStatus[state="Camera error"] {
    background: #111111;
    border-color: #f4f4f4;
    color: #ffffff;
    font-weight: 700;
}
QPushButton, QComboBox {
    background: #272727;
    border: 1px solid #505050;
    border-radius: 7px;
    min-height: 34px;
    padding: 0 11px;
}
QPushButton { font-weight: 600; }
QPushButton:hover, QComboBox:hover {
    background: #353535;
    border-color: #7c7c7c;
}
QPushButton:pressed, QComboBox:on { background: #141414; }
QPushButton:focus, QComboBox:focus { border-color: #f4f4f4; }
QPushButton#primary { background: #f4f4f4; border-color: #f4f4f4; color: #111111; }
QPushButton#primary:hover { background: #dcdcdc; border-color: #dcdcdc; }
QPushButton#primary:pressed { background: #bcbcbc; border-color: #bcbcbc; }
QPushButton#primary:focus { border: 2px solid #909090; min-height: 32px; padding: 0 10px; }
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled {
    background: #202020;
    border-color: #363636;
    color: #8d8d8d;
}
QComboBox { padding-right: 27px; }
QComboBox::drop-down { border: 0; width: 24px; }
QComboBox::down-arrow { width: 0; height: 0; }
QComboBox QAbstractItemView {
    background: #242424;
    border: 1px solid #555555;
    color: #f4f4f4;
    selection-background-color: #f4f4f4;
    selection-color: #111111;
    outline: 0;
}
QComboBox QAbstractItemView::item {
    min-height: 28px;
    padding: 0 6px;
}
QComboBox QAbstractItemView::item:selected {
    background: #f4f4f4;
    color: #111111;
}
QComboBox QAbstractItemView::item:disabled { color: #909090; }
QToolTip {
    background: #272727;
    color: #f4f4f4;
    border: 1px solid #626262;
    padding: 4px;
}
"""
