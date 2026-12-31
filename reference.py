"""Local portrait selection, suitability feedback and thumbnail."""

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal, Slot
from PySide6.QtGui import QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from config import REFERENCE_IMAGE_FILTER, REFERENCE_PREVIEW_MAX_EDGE
from synthesis import Portrait


class _PortraitStatus(QLabel):
    """Keep the detection result readable when the filename is too wide."""

    _status = ""

    def set_path(self, path: Path | None) -> None:
        self._status = f"1 face detected · Ready · {path.name}" if path else ""
        self.setToolTip(str(path) if path else "")
        self._refresh()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        self.setText(self.fontMetrics().elidedText(
            self._status, Qt.TextElideMode.ElideRight, self.contentsRect().width()
        ))


class ReferencePanel(QFrame):
    check_requested = Signal(QImage)
    changed = Signal()

    def __init__(self, coverage: QComboBox | None = None) -> None:
        super().__init__()
        self.setObjectName("card")
        self.reference_path: Path | None = None
        self.portrait: Portrait | None = None
        self._pending: tuple[Path, QImage] | None = None

        self._thumbnail = QLabel(objectName="referenceThumbnail")
        self._thumbnail.setFixedSize(58, 58)
        self._thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumbnail.setAccessibleName("Reference image thumbnail")

        self._title = QLabel("Reference face", objectName="sectionTitle")
        self._guidance = QLabel(objectName="secondary", wordWrap=True)
        self._guidance.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.show_guidance("Face")
        self._detail = _PortraitStatus(objectName="secondary", textFormat=Qt.TextFormat.PlainText)
        self._detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._detail.setStyleSheet("color: #8ee6c1")
        self._error = QLabel(objectName="referenceError", textFormat=Qt.TextFormat.PlainText)
        self._error.setWordWrap(True)
        self._error.hide()

        self._choose = QPushButton("Choose image…")
        self._choose.clicked.connect(self._choose_image)
        self._remove = QPushButton("Remove")
        self._remove.setAccessibleName("Remove reference image")
        self._remove.clicked.connect(self.clear_image)

        info = QVBoxLayout()
        info.setSpacing(3)
        info.addWidget(self._title)
        info.addWidget(self._guidance)
        info.addWidget(self._detail)
        info.addWidget(self._error)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(12)
        layout.addWidget(self._thumbnail)
        layout.addLayout(info, 1)
        if coverage is not None:
            label = QLabel("Coverage", objectName="fieldLabel")
            label.setBuddy(coverage)
            coverage.setAccessibleName("Coverage")
            layout.addWidget(label)
            layout.addWidget(coverage)
        layout.addWidget(self._remove)
        layout.addWidget(self._choose)
        self.clear_image()

    @Slot(str)
    def show_guidance(self, mode: str) -> None:
        framing = {
            "Face": "Include the forehead, eyes and chin.",
            "Head": "Include the hairline, full hairstyle and chin.",
            "Person": "Include hair, neck and clothing. Keep the face large and clear.",
        }
        self._guidance.setText(
            f"JPG, PNG, WebP or BMP · One well-lit, front-facing portrait. {framing[mode]}"
        )

    def _choose_image(self) -> None:
        directory = str(self.reference_path.parent) if self.reference_path else ""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Choose a reference face image", directory, REFERENCE_IMAGE_FILTER
        )
        if filename:
            self.load_image(Path(filename))

    def load_image(self, path: Path) -> None:
        if self._pending is not None:
            return
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        reader.setDecideFormatFromContent(True)
        if bytes(reader.format()).lower() not in (b"jpeg", b"jpg", b"png", b"webp", b"bmp"):
            self._show_error("Choose a readable JPG, PNG, WebP or BMP photo.")
            return
        size = reader.size()
        if max(size.width(), size.height()) > REFERENCE_PREVIEW_MAX_EDGE:
            limit = QSize(REFERENCE_PREVIEW_MAX_EDGE, REFERENCE_PREVIEW_MAX_EDGE)
            reader.setScaledSize(size.scaled(limit, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        if image.isNull():
            self._show_error("Could not open this image. Try another photo.")
            return
        self._pending = (path, image)
        self._error.hide()
        self._title.setText("Checking portrait…")
        self._choose.setEnabled(False)
        self._remove.setEnabled(False)
        self.check_requested.emit(image)

    def _show_error(self, message: str) -> None:
        if self.portrait is not None:
            message += " Previous portrait retained."
        self._error.setText(message)
        self._error.show()

    @Slot(object, str)
    def finish_check(self, portrait: Portrait | None, error: str) -> None:
        if self._pending is None:
            return
        path, image = self._pending
        self._pending = None
        self._title.setText("Reference face")
        self._choose.setEnabled(True)
        self._remove.setEnabled(True)
        if portrait is None:
            self._show_error(error)
            return
        self.portrait = portrait
        self.reference_path = path
        self._detail.set_path(path)
        self._detail.show()
        # Scale at the screen's pixel density so the thumbnail stays sharp on Windows.
        density = self._thumbnail.devicePixelRatioF()
        edge = round(54 * density)
        thumbnail = QPixmap.fromImage(image).scaled(
            edge, edge, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        thumbnail.setDevicePixelRatio(density)
        self._thumbnail.setPixmap(thumbnail)
        self._choose.setText("Replace image…")
        self._remove.show()
        self._error.hide()
        self.changed.emit()

    def clear_image(self) -> None:
        self.portrait = None
        self.reference_path = None
        self._thumbnail.clear()
        self._thumbnail.setText("—")
        self._detail.set_path(None)
        self._detail.hide()
        self._choose.setText("Choose image…")
        self._remove.hide()
        self._error.hide()
        self.changed.emit()
