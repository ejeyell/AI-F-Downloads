"""Track the next camera frame while the preceding frame is composited."""

from concurrent.futures import Future, ThreadPoolExecutor
import logging

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from config import SWAP_SIZE
from devices import CPU, Device
from face_swap import FaceEngine, TrackedFrame
from inference import DeviceError
from synthesis import Portrait


class FaceWorker(QObject):
    checked = Signal(object, str)
    ready = Signal()
    processed = Signal(int, QImage, str)
    device_changed = Signal(object, str)

    def __init__(self) -> None:
        super().__init__()
        self.engine: FaceEngine | None = None
        self.size = SWAP_SIZE
        self._renderer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Blend")
        self._rendering: Future | None = None

    @Slot()
    def reset(self) -> None:
        if self.engine is not None:
            self.engine.reset()

    @Slot()
    def close(self) -> None:
        self._renderer.shutdown(wait=True)
        self._release_engine()

    def _release_engine(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def _fallback(self) -> None:
        logging.exception("Accelerator unavailable, returning to CPU")
        self._release_engine()
        self.device_changed.emit(CPU, "GPU unavailable. Switched to CPU.")

    @Slot(object, int)
    def select_device(self, device: Device, size: int = SWAP_SIZE) -> None:
        # Drain the old session on the worker thread before allocating the
        # new one. Portrait descriptors are identical across processors.
        self._release_engine()
        self.size = size
        try:
            self.engine = FaceEngine(device, size)
            self.engine.load_synthesizer()
        except DeviceError:
            self._fallback()
        except Exception:
            logging.exception("Could not initialize the local models")
            self._release_engine()
            self.device_changed.emit(CPU, "Check the files in the models folder.")
        else:
            self.device_changed.emit(device, "")

    def _engine(self) -> FaceEngine:
        if self.engine is None:
            self.engine = FaceEngine(CPU, self.size)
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
            frame = self._engine().track_frame(image, portrait, coverage)
        except DeviceError:
            self._fallback()
            frame = image, "Switching to CPU"
        except Exception:
            logging.exception("Could not process a camera frame")
            frame = image, "Face swap failed"

        # At most one render and one tracking job. A slow render cannot
        # create a backlog or finish after a newer frame.
        if self._rendering is not None:
            self._rendering.result()
        if isinstance(frame, TrackedFrame):
            self._rendering = self._renderer.submit(self._render, generation, frame)
        else:
            self._rendering = None
            self.processed.emit(generation, *frame)
        self.ready.emit()

    def _render(self, generation: int, frame: TrackedFrame) -> None:
        try:
            result, status = frame.render()
        except Exception:
            logging.exception("Could not blend the tracked frame")
            result, status = frame.original, "Face swap failed"
        self.processed.emit(generation, result, status)
