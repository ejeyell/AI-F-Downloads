"""Local camera capture and FPS measurement using Qt Multimedia."""

from time import monotonic

from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QImage, QTransform
from PySide6.QtMultimedia import (
    QCamera,
    QCameraDevice,
    QCameraFormat,
    QMediaCaptureSession,
    QVideoFrame,
    QVideoSink,
)

from config import CAMERA_START_TIMEOUT_MS, FPS_UPDATE_INTERVAL_MS, PREFERRED_CAMERA_FPS


def choose_format(
    formats: list[QCameraFormat], resolution: tuple[int, int]
) -> QCameraFormat | None:
    width, height = resolution

    def rank(camera_format: QCameraFormat) -> tuple[float, float, float]:
        size = camera_format.resolution()
        size_distance = ((size.width() - width) / width) ** 2
        size_distance += ((size.height() - height) / height) ** 2
        min_fps = camera_format.minFrameRate()
        max_fps = camera_format.maxFrameRate()
        fps_distance = max(min_fps - PREFERRED_CAMERA_FPS, PREFERRED_CAMERA_FPS - max_fps, 0)
        return size_distance, fps_distance, abs(max_fps - PREFERRED_CAMERA_FPS)

    return min(formats, key=rank, default=None)


class CameraCapture(QObject):
    frame_ready = Signal(QImage)
    fps_changed = Signal(float)
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._session: QMediaCaptureSession | None = None
        self._camera: QCamera | None = None
        self._sink: QVideoSink | None = None
        self._frame_count = 0
        self._fps_sample_start = 0.0

        self._startup_timer = QTimer(self, singleShot=True, interval=CAMERA_START_TIMEOUT_MS)
        self._startup_timer.timeout.connect(self._startup_timed_out)
        self._fps_timer = QTimer(self, interval=FPS_UPDATE_INTERVAL_MS)
        self._fps_timer.timeout.connect(self._report_fps)

    def start(self, device: QCameraDevice, resolution: tuple[int, int]) -> None:
        self.stop()
        session = QMediaCaptureSession(self)
        camera = QCamera(device, session)
        sink = QVideoSink(session)

        camera_format = choose_format(device.videoFormats(), resolution)
        if camera_format is not None:
            camera.setCameraFormat(camera_format)
        session.setCamera(camera)
        session.setVideoSink(sink)
        self._session = session
        self._camera = camera
        self._sink = sink
        camera.errorOccurred.connect(self._camera_error)
        sink.videoFrameChanged.connect(self._receive_frame)

        if not camera.isAvailable() or camera.error() != QCamera.Error.NoError:
            self._fail(camera.errorString() or "The selected camera is unavailable.")
            return

        self._startup_timer.start()
        camera.start()

    def stop(self) -> None:
        self._startup_timer.stop()
        self._fps_timer.stop()
        self._frame_count = 0
        session, camera = self._session, self._camera
        self._session = None
        self._camera = None
        self._sink = None
        if session is not None and camera is not None:
            session.setVideoSink(None)
            camera.stop()
            session.setCamera(None)
            session.deleteLater()

    @Slot(QVideoFrame)
    def _receive_frame(self, frame: QVideoFrame) -> None:
        if self.sender() is not self._sink or not frame.isValid():
            return
        image = frame.toImage()
        if image.isNull():
            return
        rotation = frame.rotation().value
        if rotation:
            image = image.transformed(QTransform().rotate(rotation))
        if frame.mirrored():
            image = image.flipped(Qt.Orientation.Horizontal)

        if not self._fps_timer.isActive():
            self._startup_timer.stop()
            self._fps_sample_start = monotonic()
            self._fps_timer.start()
        self._frame_count += 1
        self.frame_ready.emit(image)

    @Slot()
    def _report_fps(self) -> None:
        now = monotonic()
        elapsed = now - self._fps_sample_start
        fps = self._frame_count / elapsed if elapsed > 0 else 0.0
        self._frame_count = 0
        self._fps_sample_start = now
        self.fps_changed.emit(fps)

    @Slot()
    def _startup_timed_out(self) -> None:
        self._fail("The camera did not send frames. Close other apps using it and try again.")

    @Slot(QCamera.Error, str)
    def _camera_error(self, error: QCamera.Error, message: str) -> None:
        if self.sender() is self._camera and error != QCamera.Error.NoError:
            self._fail(message or "The camera reported an error.")

    def _fail(self, message: str) -> None:
        self.stop()
        self.failed.emit(message)
