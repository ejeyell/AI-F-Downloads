"""Local ArcFace identity extraction and InSwapper preview synthesis."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging

import cv2
import numpy as np
import onnxruntime as ort

from config import ENHANCE_FACE, MODEL_DIR, PROCESSING_THREADS, SKIN_TONE_MATCH, SYNTHESIS_THREADS
from tracking import Pose


# Standard five-point ArcFace template for a 112 px crop. InSwapper uses
# the same scale, with eight extra pixels on either side.
TEMPLATE = np.float32([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
])


def aligned_face(rgb: np.ndarray, points: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    # Use eye corners for alignment so looking sideways doesn't shift the head.
    features = np.float32([
        points[[33, 133]].mean(axis=0), points[[362, 263]].mean(axis=0),
        points[1], points[61], points[291],
    ])
    destination = TEMPLATE + np.float32([(size - 112) / 2, 0])
    # Least-squares similarity transform. A single scale preserves facial proportions.
    x, y = features.T
    equations = np.zeros((10, 4), np.float32)
    equations[::2, 0], equations[::2, 1], equations[::2, 2] = x, -y, 1
    equations[1::2, 0], equations[1::2, 1], equations[1::2, 3] = y, x, 1
    a, b, tx, ty = np.linalg.lstsq(equations, destination.ravel(), rcond=None)[0]
    transform = np.float32([[a, -b, tx], [b, a, ty]])
    crop = cv2.warpAffine(rgb, transform, (size, size), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)
    return crop, cv2.transform(points[None], transform)[0]


def cpu_session(filename: str, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(MODEL_DIR / filename), sess_options=options, providers=["CPUExecutionProvider"]
    )


@dataclass
class Portrait:
    identity: np.ndarray


@dataclass
class Prediction:
    pixels: np.ndarray
    points: np.ndarray
    lighting: np.ndarray
    pose: Pose


class Synthesizer:
    def __init__(self) -> None:
        self.encoder = cpu_session("arcface_w600k_r50.onnx", PROCESSING_THREADS)
        self.generator = cpu_session("inswapper_128.onnx", SYNTHESIS_THREADS)
        # The projection is InSwapper's final ONNX initializer, stored separately
        # because ONNX Runtime removes unused tensors when loading the graph.
        self.projection = np.load(MODEL_DIR / "inswapper_projection.npy", allow_pickle=False)
        self.enhancer = None
        enhancer_file = "realesr-general-x4v3.onnx"
        if ENHANCE_FACE and (MODEL_DIR / enhancer_file).is_file():
            try:
                self.enhancer = cpu_session(enhancer_file, SYNTHESIS_THREADS)
            except Exception:
                logging.exception("Could not load the optional face upscaler")
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Synthesis")
        self._pending: Future | None = None

    def encode(self, rgb: np.ndarray, points: np.ndarray) -> Portrait:
        crop, _ = aligned_face(rgb, points, 112)
        tensor = crop.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1
        embedding = self.encoder.run(None, {"input": tensor})[0]
        identity = embedding @ self.projection
        identity /= np.linalg.norm(identity)
        return Portrait(identity)

    def _generate(
        self, live: np.ndarray, aligned: np.ndarray, portrait: Portrait, pose: Pose
    ) -> Prediction:
        tensor = live.transpose(2, 0, 1)[None].astype(np.float32) / 255
        inputs = {"target": tensor, "source": portrait.identity}
        generated = self.generator.run(None, inputs)[0]
        rgb = np.clip(generated[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        lighting = cv2.addWeighted(live, 1 - SKIN_TONE_MATCH, rgb, SKIN_TONE_MATCH, 0)
        # Keep landmarks and illumination in the network's 128 px coordinates.
        # Only the texture needs to be enhanced, once per neural update.
        if self.enhancer is not None:
            try:
                enhanced = self.enhancer.run(None, {"input": np.clip(generated, 0, 1)})[0]
                rgb = np.ascontiguousarray(
                    np.clip(enhanced[0].transpose(1, 2, 0) * 255, 0, 255), dtype=np.uint8
                )
            except Exception:
                logging.exception("Face enhancement failed, using native resolution")
                self.enhancer = None
        return Prediction(rgb, aligned, lighting, pose)

    def update(
        self, rgb: np.ndarray, points: np.ndarray, portrait: Portrait, pose: Pose
    ) -> Prediction | None:
        # Only schedule the newest crop when the previous prediction completes.
        # Landmark tracking continues to animate the last result in between.
        prediction = None
        if self._pending is not None:
            if not self._pending.done():
                return None
            finished, self._pending = self._pending, None
            prediction = finished.result()
        crop, aligned = aligned_face(rgb, points, 128)
        self._pending = self._pool.submit(self._generate, crop, aligned, portrait, pose)
        return prediction

    def reset(self) -> None:
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def close(self) -> None:
        self.reset()
        self._pool.shutdown(wait=True, cancel_futures=True)
