"""Run photo validation and live face processing on one Qt worker thread."""

import logging

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from face_swap import FaceEngine
from synthesis import Portrait


class FaceWorker(QObject):
    checked = Signal(object, str)
    processed = Signal(int, QImage, str)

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

    @Slot(QImage)
    def check_photo(self, photo: QImage) -> None:
        try:
            if self.engine is None:
                self.engine = FaceEngine()
            portrait = self.engine.prepare(photo)
        except ValueError as error:
            self.checked.emit(None, str(error))
        except Exception:
            logging.exception("Could not process the reference image")
            self.checked.emit(None, "Face detection failed. Check the files in the models folder.")
        else:
            self.checked.emit(portrait, "")

    @Slot(int, QImage, object)
    def process(self, generation: int, image: QImage, portrait: Portrait) -> None:
        try:
            result, status = self.engine.apply(image, portrait)
        except Exception:
            logging.exception("Could not process a camera frame")
            result, status = image, "Face swap failed"
        self.processed.emit(generation, result, status)
