"""Main window that connects local capture to the two preview panels."""

from time import monotonic

from PySide6.QtCore import QByteArray, QPointF, QSignalBlocker, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QImage, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from appearance import MODEL as SEGMENTER
from camera import CameraCapture
from config import (
    APP_NAME, APP_VERSION, DEFAULT_COVERAGE, DEFAULT_RESOLUTION, MINIMUM_WINDOW_SIZE,
    RESOLUTIONS, SWAP_SIZE, WINDOW_SIZE, model_installed,
)
from devices import Device, devices, enhancement_available
from inference import GPU_AVAILABLE
from preview import PreviewPanel, camera_icon
from processing import FaceWorker
from reference import ReferencePanel


class SelectionBox(QComboBox):
    def __init__(self) -> None:
        super().__init__()
        # The native menu delegate can override the selected background
        # while retaining our dark text. Paint both with the Qt stylesheet.
        self.setItemDelegate(QStyledItemDelegate(self))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self.palette().buttonText().color(), 1.5))
        x, y = self.width() - 14, self.height() / 2
        painter.drawPolyline([QPointF(x - 4, y - 2), QPointF(x, y + 2), QPointF(x + 4, y - 2)])
        painter.end()


class MainWindow(QMainWindow):
    process_requested = Signal(int, QImage, object, str)
    reset_requested = Signal()
    device_requested = Signal(object, int)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.setMinimumSize(*MINIMUM_WINDOW_SIZE)
        available = self.screen().availableGeometry()
        self.resize(
            min(WINDOW_SIZE[0], available.width() - 24),
            min(WINDOW_SIZE[1], available.height() - 44),
        )

        self._capture = CameraCapture(self)
        self._capture.frame_ready.connect(self._show_frame)
        self._capture.fps_changed.connect(self._show_fps)
        self._capture.failed.connect(self._capture_failed)
        self._media_devices = QMediaDevices(self)
        self._active_device_id: QByteArray | None = None
        self._actual_size = QSize()
        self._status = QLabel(objectName="cameraStatus")
        self._switching = False
        self._processor = SelectionBox()
        self._processor.setAccessibleName("AI processor")
        self._processors = devices()
        for index, device in enumerate(self._processors):
            self._processor.addItem(device.label)
            hint = device.description
            if device.index is not None and not GPU_AVAILABLE:
                self._processor.model().item(index).setEnabled(False)
                hint = "Install the DirectML runtime described in README.md to use this GPU."
            elif device.hybrid and not enhancement_available():
                self._processor.model().item(index).setEnabled(False)
                hint = "Hybrid mode needs the local Real-ESRGAN model and ENHANCE_FACE enabled."
            self._processor.setItemData(index, hint, Qt.ItemDataRole.ToolTipRole)
        self._processor.setToolTip(self._processors[0].description)
        self._processor.currentIndexChanged.connect(self._select_processor)
        self._processor_label = QLabel("AI processor", objectName="fieldLabel")
        self._processor_label.setBuddy(self._processor)
        self._camera_select = SelectionBox()
        self._camera_select.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._camera_select.setMinimumWidth(86)
        self._resolution_select = SelectionBox()
        self._resolution_select.setMinimumWidth(116)
        for width, height in RESOLUTIONS:
            self._resolution_select.addItem(f"{width} × {height}", QSize(width, height))
        self._resolution_select.setCurrentIndex(RESOLUTIONS.index(DEFAULT_RESOLUTION))
        self._model = SelectionBox()
        for size, label, hint in (
            (256, "Classic · 256", "HyperSwap from v0.1.9 with a native 256 × 256 face."),
            (512, "SimSwap · 512", "Native 512 × 512 face with portrait guidance."),
        ):
            self._model.addItem(label, size)
            index = self._model.count() - 1
            if not model_installed(size):
                self._model.model().item(index).setEnabled(False)
                hint = "Run setup_models.py to install this model."
            self._model.setItemData(index, hint, Qt.ItemDataRole.ToolTipRole)
        self._model.setCurrentIndex(self._model.findData(SWAP_SIZE))
        self._model.currentIndexChanged.connect(self._select_processor)

        self._refresh_button = QPushButton("Refresh")
        self._refresh_button.setAccessibleName("Refresh camera list")
        self._refresh_button.clicked.connect(self.refresh_cameras)
        self._start_button = QPushButton("Start camera", objectName="primary")
        self._start_button.clicked.connect(self.start_camera)
        self._stop_button = QPushButton("Stop camera")
        self._stop_button.clicked.connect(self.stop_camera)

        self._original = PreviewPanel("Original camera", "— FPS", show_resolution=True)
        self._ai = PreviewPanel("AI camera", "Choose a photo", portrait=True)
        self._coverage = SelectionBox()
        for name, hint in (
            ("Face", "Swap facial features only."),
            ("Head", "Also match hair color, strand detail and skin tone."),
            ("Person", "Also match visible body skin and clothing colors."),
        ):
            self._coverage.addItem(name)
            self._coverage.setItemData(self._coverage.count() - 1, hint, Qt.ItemDataRole.ToolTipRole)
        if SEGMENTER.is_file():
            self._coverage.setCurrentText(DEFAULT_COVERAGE)
            self._coverage.setToolTip("For Head or Person, include hair or clothing in the reference.")
        else:
            self._coverage.setEnabled(False)
            self._coverage.setToolTip("Run setup_models.py to enable Head and Person.")
        self.reference_panel = ReferencePanel(self._coverage)
        self.reference_panel.show_guidance(self._coverage.currentText())
        self._coverage.currentTextChanged.connect(self.reference_panel.show_guidance)
        self._generation = 0
        self._processing = False
        self._ai_started = 0.0
        self._ai_count = 0
        self._ai_rate = ""
        self._latest_image: QImage | None = None
        self._thread = QThread(self)
        self._worker = FaceWorker()
        self._worker.moveToThread(self._thread)
        self._thread.finished.connect(self._worker.close)
        self._thread.finished.connect(self._worker.deleteLater)
        self.reset_requested.connect(self._worker.reset)
        self.device_requested.connect(self._worker.select_device)
        self._worker.device_changed.connect(self._processor_ready)
        self.reference_panel.check_requested.connect(self._worker.check_photo)
        self._worker.checked.connect(self.reference_panel.finish_check)
        self.reference_panel.changed.connect(self._reset_swap)
        self.process_requested.connect(self._worker.process)
        self._worker.ready.connect(self._request_latest)
        self._worker.processed.connect(self._display_result)
        QApplication.instance().aboutToQuit.connect(self._shutdown)
        self._assemble()
        self._media_devices.videoInputsChanged.connect(self.refresh_cameras)
        self.refresh_cameras()
        self._thread.start()

    def _assemble(self) -> None:
        workspace = QWidget(objectName="workspace")
        self.setCentralWidget(workspace)
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(24, 21, 24, 21)
        layout.setSpacing(15)

        logo = QLabel()
        logo.setPixmap(camera_icon(40, density=self.devicePixelRatioF()))
        title = QLabel(APP_NAME, objectName="appTitle")
        header = QHBoxLayout()
        header.setSpacing(11)
        header.addWidget(logo)
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self._processor_label)
        header.addWidget(self._processor)
        header.addWidget(self._status)
        layout.addLayout(header)

        controls = QFrame(objectName="card")
        toolbar = QHBoxLayout(controls)
        toolbar.setContentsMargins(14, 10, 14, 12)
        toolbar.setSpacing(9)
        toolbar.addLayout(self._control_field("Camera", self._camera_select), 1)
        toolbar.addWidget(self._refresh_button, alignment=Qt.AlignmentFlag.AlignBottom)
        toolbar.addLayout(self._control_field("Resolution", self._resolution_select))
        toolbar.addLayout(self._control_field("Face model", self._model))
        toolbar.addWidget(self._start_button, alignment=Qt.AlignmentFlag.AlignBottom)
        toolbar.addWidget(self._stop_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addWidget(controls)

        previews = QHBoxLayout()
        previews.setSpacing(15)
        previews.addWidget(self._original, 1)
        previews.addWidget(self._ai, 1)
        layout.addLayout(previews, 1)
        layout.addWidget(self.reference_panel)

    @staticmethod
    def _control_field(title: str, combo: QComboBox) -> QVBoxLayout:
        label = QLabel(title, objectName="fieldLabel")
        label.setBuddy(combo)
        combo.setAccessibleName(title)
        layout = QVBoxLayout()
        layout.setSpacing(5)
        layout.addWidget(label)
        layout.addWidget(combo)
        return layout

    @Slot()
    def refresh_cameras(self) -> None:
        selected_id = self._camera_select.currentData()
        devices = self._media_devices.videoInputs()
        default_id = self._media_devices.defaultVideoInput().id()

        with QSignalBlocker(self._camera_select):
            self._camera_select.clear()
            for device in devices:
                self._camera_select.addItem(device.description(), device.id())
            if devices:
                selected_index = self._camera_select.findData(selected_id)
                if selected_index < 0:
                    selected_index = self._camera_select.findData(default_id)
                self._camera_select.setCurrentIndex(max(0, selected_index))
            else:
                self._camera_select.addItem("None")

        self._devices = devices
        if self._active_device_id is not None:
            if self._camera_select.findData(self._active_device_id) < 0:
                self._capture.stop()
                self._capture_failed("The active camera was disconnected.")
            return

        self._show_idle()

    @Slot()
    def start_camera(self) -> None:
        if not self._devices or self._active_device_id is not None:
            return
        device = self._devices[self._camera_select.currentIndex()]
        resolution = self._resolution_select.currentData()
        self._active_device_id = device.id()
        self._set_status("Starting")
        self._update_controls()
        self._original.show_message("Starting camera…", "Waiting for the first frame.")
        self._capture.start(device, (resolution.width(), resolution.height()))

    @Slot()
    def _select_processor(self) -> None:
        self._switching = True
        self._processor.setEnabled(False)
        self._model.setEnabled(False)
        self._processor_label.setText("Loading…")
        self._generation += 1
        self._latest_image = None
        self._ai.set_badge("Loading model…")
        self.device_requested.emit(self._processors[self._processor.currentIndex()], self._model.currentData())

    @Slot(object, str)
    def _processor_ready(self, device: Device, error: str) -> None:
        self._switching = False
        with QSignalBlocker(self._processor):
            self._processor.setCurrentIndex(self._processors.index(device))
        self._processor.setEnabled(True)
        self._model.setEnabled(True)
        self._processor_label.setText("CPU fallback" if error else "AI processor")
        self._processor_label.setToolTip(error or device.description)
        self._processor.setToolTip(error or device.description)
        self._reset_swap()
        if error:
            self._ai.set_badge("CPU fallback")

    @Slot()
    def stop_camera(self) -> None:
        self._capture.stop()
        self._show_idle()

    @Slot(QImage)
    def _show_frame(self, image: QImage) -> None:
        if self._active_device_id is None:
            return
        if self._actual_size != image.size():
            self._actual_size = image.size()
            self._original.set_resolution(self._actual_size)
            self._set_status("Live")
        frame = QPixmap.fromImage(image)
        self._original.show_frame(frame)
        portrait = self.reference_panel.portrait
        if portrait is None or self._switching:
            self._ai.show_frame(frame)
        elif self._processing:
            # Replace any waiting frame with the latest expression.
            self._latest_image = image
        else:
            self._processing = True
            self.process_requested.emit(self._generation, image, portrait, self._coverage.currentText())

    @Slot()
    def _request_latest(self) -> None:
        if self._latest_image is None:
            self._processing = False
        else:
            self.process_requested.emit(
                self._generation, self._latest_image, self.reference_panel.portrait,
                self._coverage.currentText(),
            )
            self._latest_image = None

    @Slot(int, QImage, str)
    def _display_result(self, generation: int, image: QImage, status: str) -> None:
        if generation != self._generation or self._active_device_id is None:
            return
        if status in ("Face swap active", "Face only"):
            now = monotonic()
            if not self._ai_started:
                self._ai_started = now
            else:
                self._ai_count += 1
                elapsed = now - self._ai_started
                if elapsed >= 1:
                    self._ai_rate = f" · {self._ai_count / elapsed:.1f} FPS"
                    self._ai_started, self._ai_count = now, 0
            status += self._ai_rate
        else:
            self._reset_ai_fps()
        self._ai.set_badge(status)
        self._ai.show_frame(QPixmap.fromImage(image))

    def _reset_ai_fps(self) -> None:
        self._ai_started = 0.0
        self._ai_count = 0
        self._ai_rate = ""

    @Slot()
    def _reset_swap(self) -> None:
        # Ignore any result still in flight from an older photo or camera session.
        self._reset_ai_fps()
        self._generation += 1
        self._latest_image = None
        self.reset_requested.emit()
        if self._switching:
            self._ai.set_badge("Loading model…")
        elif self.reference_panel.portrait is None:
            self._ai.set_badge("Choose a photo")
            self._ai.show_message("Add a reference face", "Choose a portrait below to enable face swap.")
        else:
            self._ai.set_badge("Ready")
            self._ai.show_message("Waiting for camera", "Face the camera to apply the portrait.")

    @Slot(float)
    def _show_fps(self, fps: float) -> None:
        self._original.set_badge(f"{fps:.1f} FPS")

    @Slot(str)
    def _capture_failed(self, message: str) -> None:
        self._show_idle()
        self._set_status("Camera error")
        self._original.show_message("Camera unavailable", message)

    def _show_idle(self) -> None:
        self._active_device_id = None
        self._actual_size = QSize()
        self._original.set_resolution(self._actual_size)
        self._original.set_badge("— FPS")
        self._reset_swap()
        if self._devices:
            self._set_status("Camera off")
            self._original.show_message("Camera is off", "Start the selected camera to see its preview.")
        else:
            self._set_status("No camera")
            self._original.show_message("No camera detected", "Connect a webcam and select Refresh.")
        self._update_controls()

    def _set_status(self, state: str) -> None:
        self._status.setText(state)
        self._status.setProperty("state", state)
        self._status.style().unpolish(self._status)
        self._status.style().polish(self._status)

    def _update_controls(self) -> None:
        active = self._active_device_id is not None
        can_start = bool(self._devices) and not active
        self._camera_select.setEnabled(can_start)
        self._resolution_select.setEnabled(not active)
        self._refresh_button.setEnabled(not active)
        self._start_button.setEnabled(can_start)
        self._stop_button.setEnabled(active)

    @Slot()
    def _shutdown(self) -> None:
        self._capture.stop()
        self._thread.quit()
        self._thread.wait()

    def closeEvent(self, event) -> None:
        self._shutdown()
        super().closeEvent(event)
