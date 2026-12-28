"""Launch the AI Face Camera desktop application."""

import sys

from PySide6.QtWidgets import QApplication

from config import APP_NAME, APP_VERSION
from preview import application_icon
from theme import apply_theme
from window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setWindowIcon(application_icon())
    apply_theme(app)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
