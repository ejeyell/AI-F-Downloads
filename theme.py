"""Dark palette and widget styles for the desktop interface."""

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    palette = app.palette()
    colors = {
        QPalette.ColorRole.Window: "#0d1422",
        QPalette.ColorRole.WindowText: "#edf1fb",
        QPalette.ColorRole.Base: "#101928",
        QPalette.ColorRole.AlternateBase: "#151f31",
        QPalette.ColorRole.Text: "#edf1fb",
        QPalette.ColorRole.Button: "#192438",
        QPalette.ColorRole.ButtonText: "#edf1fb",
        QPalette.ColorRole.Highlight: "#315ad0",
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.ToolTipBase: "#1c2940",
        QPalette.ColorRole.ToolTipText: "#edf1fb",
        QPalette.ColorRole.PlaceholderText: "#a0adc6",
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#758299"))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


STYLESHEET = """
QWidget#workspace { background: #0d1422; }
QLabel { background: transparent; }
QFrame#card {
    background: #141e2f;
    border: 1px solid #28364e;
    border-radius: 12px;
}
QFrame#viewport {
    background: #090e18;
    border: 1px solid #28364e;
    border-radius: 8px;
}
QLabel#appTitle { font-size: 26px; font-weight: 700; }
QLabel#sectionTitle { font-size: 15px; font-weight: 700; }
QLabel#fieldLabel { font-size: 12px; font-weight: 600; color: #b1bed5; }
QLabel#emptyTitle { font-size: 15px; font-weight: 600; }
QLabel#secondary { color: #a0adc6; }
QLabel#referenceError { color: #ffb6bb; }
QLabel#referenceThumbnail {
    background: #0d1626;
    border: 1px solid #2a3c58;
    border-radius: 8px;
    color: #93a5c8;
    font-size: 18px;
}
QLabel#previewBadge {
    background: #1c2a42;
    border: 1px solid #304360;
    border-radius: 7px;
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 600;
    color: #c0cdec;
}
QLabel#cameraStatus {
    background: #192437;
    border: 1px solid #33435d;
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    color: #bac7de;
}
QLabel#cameraStatus[state="Live"] {
    background: #12342e;
    border-color: #295f50;
    color: #8ee6c1;
}
QLabel#cameraStatus[state="Starting"] {
    background: #332b1d;
    border-color: #655338;
    color: #f0cf83;
}
QLabel#cameraStatus[state="Camera error"] {
    background: #361f2b;
    border-color: #683b49;
    color: #ffb6bb;
}
QPushButton, QComboBox {
    background: #19263a;
    border: 1px solid #344560;
    border-radius: 7px;
    min-height: 34px;
    padding: 0 11px;
}
QPushButton { font-weight: 600; }
QPushButton:hover, QComboBox:hover {
    background: #202f48;
    border-color: #4c6290;
}
QPushButton:pressed { background: #111c2e; }
QPushButton:focus, QComboBox:focus { border-color: #9ab2ff; }
QPushButton#primary { background: #315ad0; border-color: #5c7aeb; color: white; }
QPushButton#primary:hover { background: #3b65df; border-color: #8da7ff; }
QPushButton#primary:pressed { background: #244ab9; }
QPushButton#primary:focus { border-color: #b8c9ff; }
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled {
    background: #172133;
    border-color: #29364d;
    color: #758299;
}
QComboBox { padding-right: 27px; }
QComboBox::drop-down { border: 0; width: 24px; }
QComboBox::down-arrow { width: 0; height: 0; }
QComboBox QAbstractItemView {
    background: #19263a;
    border: 1px solid #405474;
    selection-background-color: #315ad0;
    selection-color: #ffffff;
    outline: 0;
}
QToolTip { border: 1px solid #405474; padding: 4px; }
"""
