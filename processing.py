"""Run photo validation and live face processing on one Qt worker thread."""

import logging

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from devices import CPU, Device
from face_swap import FaceEngine
from inference import DeviceError
from synthesis import Portrait


class FaceWorker(QObject):
    checked = Signal(object, str)
    processed = Signal(int, QImage, str)
    device_changed = Signal(object, str)

    def __init__(self) -> None:
        super().__init__()
        self.engine: FaceEngine | None = None

    @Slot()
    def reset(self) -> None:
        if self.engine is not None:
            self.engine.reset()

    @Slot()
    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def _fallback(self) -> None:
        logging.exception("Accelerator unavailable, returning to CPU")
        self.close()
        self.device_changed.emit(CPU, "GPU unavailable. Switched to CPU.")

    @Slot(object)
    def select_device(self, device: Device) -> None:
        # Drain the old session on the worker thread before allocating the
        # new one. Portrait descriptors are identical across processors.
        self.close()
        try:
            self.engine = FaceEngine(device)
            self.engine.load_synthesizer()
        except DeviceError:
            self._fallback()
        except Exception:
            logging.exception("Could not initialize the local models")
            self.close()
            self.device_changed.emit(CPU, "Check the files in the models folder.")
        else:
            self.device_changed.emit(device, "")

    def _engine(self) -> FaceEngine:
        if self.engine is None:
            self.engine = FaceEngine(CPU)
        return self.engine

    @Slot(QImage)
    def check_photo(self, photo: QImage) -> None:
        try:
            try:
                portrait = self._engine().prepare(photo)
            except DeviceError:
                self._fallback()
                portrait = self._engine().prepare(photo)
        except ValueError as error:
            self.checked.emit(None, str(error))
        except Exception:
            logging.exception("Could not process the reference image")
            self.checked.emit(None, "Face detection failed. Check the files in the models folder.")
        else:
            self.checked.emit(portrait, "")

    @Slot(int, QImage, object, str)
    def process(self, generation: int, image: QImage, portrait: Portrait, coverage: str) -> None:
        try:
            result, status = self._engine().apply(image, portrait, coverage)
        except DeviceError:
            self._fallback()
            result, status = image, "Switching to CPU"
        except Exception:
            logging.exception("Could not process a camera frame")
            result, status = image, "Face swap failed"
        self.processed.emit(generation, result, status)
