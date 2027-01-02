"""Camera panels and aspect-ratio-preserving frame display."""

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from theme import ICON_STROKE, ICON_TILE, INK, PAPER, VIEWPORT


def camera_icon(size: int, foreground: str = INK, background: str = PAPER, *,
                portrait: bool = False, density: float = 1.0) -> QPixmap:
    pixels = round(size * density)
    icon = QPixmap(pixels, pixels)
    icon.fill(Qt.GlobalColor.transparent)
    painter = QPainter(icon)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(pixels / 48, pixels / 48)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(background))
    painter.drawRoundedRect(QRectF(0, 0, 48, 48), 12, 12)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    pen = QPen(QColor(foreground), 2.5 if background == PAPER else 2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    if portrait:
        # Four framing marks surround the reference portrait.
        painter.translate(24, 24)
        for _ in range(4):
            painter.drawPolyline([QPointF(-12, -7), QPointF(-12, -12), QPointF(-7, -12)])
            painter.rotate(90)
        painter.drawEllipse(QRectF(-4, -8, 8, 8))
        painter.drawArc(QRectF(-8, 3, 16, 12), 0, 180 * 16)
    else:
        painter.drawRoundedRect(QRectF(11, 16, 26, 18), 4, 4)
        painter.drawPolyline([QPointF(18, 16), QPointF(20, 12), QPointF(28, 12), QPointF(30, 16)])
        painter.drawEllipse(QRectF(19.5, 20.5, 9, 9))
    painter.end()
    icon.setDevicePixelRatio(density)
    return icon


def application_icon() -> QIcon:
    icon_path = Path(__file__).resolve().parent / "launcher" / "AI Face Camera.ico"
    icon = QIcon(str(icon_path))
    return icon if not icon.isNull() else QIcon(camera_icon(96))


def _fit_frame(frame: QPixmap, size: QSize) -> QImage:
    """Scale once to the panel's physical pixels, retaining the source frame."""
    image = frame.toImage()
    if image.size() == size:
        return image
    # The 32-bit format has no padding between rows. Write directly into
    # Qt's output buffer so the view can repaint without another conversion.
    source = image.convertToFormat(QImage.Format.Format_RGB32)
    result = QImage(size, QImage.Format.Format_RGB32)
    pixels = np.frombuffer(source.constBits(), np.uint8).reshape(source.height(), -1, 4)
    output = np.frombuffer(result.bits(), np.uint8).reshape(size.height(), -1, 4)
    # Average the camera pixels covered by each display pixel even for a
    # small reduction. Cubic point sampling can shimmer as fine edges move.
    method = cv2.INTER_AREA if size.width() < source.width() else cv2.INTER_CUBIC
    cv2.resize(pixels, size.toTuple(), dst=output, interpolation=method)
    return result


class VideoSurface(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._frame = QPixmap()
        self._display = QImage()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def set_frame(self, frame: QPixmap) -> None:
        self._frame = frame
        self._display = QImage()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(VIEWPORT))
        ratio = self.devicePixelRatioF()
        viewport = self.size() * ratio
        size = self._frame.size().scaled(viewport, Qt.AspectRatioMode.KeepAspectRatio)
        if not self._frame.isNull() and not size.isEmpty():
            if self._display.size() != size:
                self._display = _fit_frame(self._frame, size)
            self._display.setDevicePixelRatio(ratio)
            x = (viewport.width() - size.width()) // 2
            y = (viewport.height() - size.height()) // 2
            painter.drawImage(QPointF(x / ratio, y / ratio), self._display)
        painter.end()


class PreviewPanel(QFrame):
    def __init__(self, title: str, badge: str, *, show_resolution: bool = False,
                 portrait: bool = False) -> None:
        super().__init__()
        self.setObjectName("card")

        heading = QLabel(title, objectName="sectionTitle")
        self._badge = QLabel(badge, objectName="previewBadge")
        self._resolution = QLabel(objectName="previewBadge")
        self._resolution.hide()
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(heading)
        header.addStretch()
        if show_resolution:
            header.addWidget(self._resolution)
        header.addWidget(self._badge)

        viewport = QFrame(objectName="viewport")
        # Leave room for a wrapped validation message at the minimum window size.
        viewport.setMinimumSize(QSize(280, 136))
        self._stack = QStackedLayout(viewport)
        self._stack.setContentsMargins(1, 1, 1, 1)
        self._empty = QWidget()
        self._empty.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        empty_layout = QVBoxLayout(self._empty)
        empty_layout.setContentsMargins(18, 14, 18, 14)
        empty_layout.setSpacing(8)
        icon = QLabel()
        icon.setPixmap(camera_icon(48, ICON_STROKE, ICON_TILE,
                                  portrait=portrait, density=self.devicePixelRatioF()))
        self._empty_title = QLabel(objectName="emptyTitle", alignment=Qt.AlignmentFlag.AlignCenter)
        self._empty_detail = QLabel(
            objectName="secondary",
            alignment=Qt.AlignmentFlag.AlignCenter,
            textFormat=Qt.TextFormat.PlainText,
            wordWrap=True,
        )
        empty_layout.addStretch()
        empty_layout.addWidget(icon, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addSpacing(4)
        empty_layout.addWidget(self._empty_title)
        empty_layout.addWidget(self._empty_detail)
        empty_layout.addStretch()

        self._video = VideoSurface()
        self._stack.addWidget(self._empty)
        self._stack.addWidget(self._video)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 13, 14, 14)
        layout.setSpacing(12)
        layout.addLayout(header)
        layout.addWidget(viewport, 1)

    def set_badge(self, text: str) -> None:
        self._badge.setText(text)

    def set_resolution(self, size: QSize) -> None:
        self._resolution.setVisible(not size.isEmpty())
        if not size.isEmpty():
            self._resolution.setText(f"{size.width()} × {size.height()}")

    def show_frame(self, frame: QPixmap) -> None:
        self._video.set_frame(frame)
        if self._stack.currentWidget() is not self._video:
            self._stack.setCurrentWidget(self._video)

    def show_message(self, title: str, detail: str) -> None:
        self._video.set_frame(QPixmap())
        self._empty_title.setText(title)
        self._empty_detail.setText(detail)
        self._stack.setCurrentWidget(self._empty)
