"""Local ArcFace identity extraction and native 256 px HyperSwap synthesis."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import logging

import cv2
import numpy as np

from appearance import Parts
from config import (
    ENHANCEMENT_STRENGTH, ENHANCER_FILE, GPU_IDENTITY_REFINEMENT, LIVE_IDENTITY_SUPPRESSION,
    PROCESSING_THREADS, REUSE_STABLE_TEXTURE, SKIN_TONE_MATCH, SWAP_MODEL, SWAP_SIZE,
    SYNTHESIS_THREADS,
)
from devices import CPU, Device, enhancement_available
from inference import DeviceError, run, session
from tracking import Pose, normalize_light


# Standard five-point ArcFace template for a 112 px identity crop.
TEMPLATE = np.float32([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
])


def _camera_support(shape: tuple[int, int], transform: np.ndarray, size: int) -> np.ndarray | None:
    """Mark the real camera samples in a crop, including after head roll."""
    height, width = shape
    inverse = cv2.invertAffineTransform(transform)
    y, x = np.ogrid[:size, :size]
    u = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
    v = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
    distance = np.minimum(np.minimum(u, width - 1 - u), np.minimum(v, height - 1 - v))
    # Leave room for cubic interpolation and scale the fade with the crop.
    inset = (distance - 2) * np.linalg.norm(transform[0, :2])
    margin = size * 0.047
    if inset.min() >= margin:
        return None
    fade = np.clip(inset / margin, 0, 1).astype(np.float32)
    return fade * fade * (3 - 2 * fade)


def _sample_crop(rgb: np.ndarray, transform: np.ndarray, size: int) -> np.ndarray:
    """Integrate each model pixel over its footprint in the camera image."""
    scale = np.linalg.norm(transform[0, :2])
    # Single-point sampling aliases eyelashes and stubble on large faces.
    # Keep the original pixel centers when taking several samples per axis.
    factor = min(4, max(1, int(np.ceil(0.9 / max(scale, 1e-5)))))
    matrix = transform * factor
    matrix[:, 2] += (factor - 1) * 0.5
    crop = cv2.warpAffine(rgb, matrix, (size * factor, size * factor),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if factor > 1:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return crop


def aligned_face(rgb: np.ndarray, points: np.ndarray, size: int,
                 pose: Pose | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    # Use eye corners for alignment so looking sideways doesn't shift the head.
    features = np.float32([
        points[[33, 133]].mean(axis=0), points[[362, 263]].mean(axis=0),
        points[1], points[61], points[291],
    ])
    # HyperSwap uses the padded ArcFace template at twice its original scale.
    # Sample directly from the full camera image at the model's resolution.
    destination = TEMPLATE if size == 112 else (TEMPLATE + [8.5, 0.5]) * (size / 128) - 0.5
    # Least-squares similarity transform. A single scale preserves facial proportions.
    x, y = features.T
    equations = np.zeros((10, 4), np.float32)
    equations[::2, 0], equations[::2, 1], equations[::2, 2] = x, -y, 1
    equations[1::2, 0], equations[1::2, 1], equations[1::2, 3] = y, x, 1
    a, b, tx, ty = np.linalg.lstsq(equations, destination.ravel(), rcond=None)[0]
    transform = np.float32([[a, -b, tx], [b, a, ty]])
    if pose is not None and max(abs(pose.yaw), abs(pose.pitch)) > 28:
        # The two eyes or the nose and mouth can project almost on top of
        # each other. Keep the entire visible forehead, chin and nose in frame.
        rotated = cv2.transform(points[None, :468], transform)[0]
        low, high = rotated.min(axis=0), rotated.max(axis=0)
        scale = min(1.0, (size - 6) / max(1, (high - low).max()))
        transform *= scale
        transform[:, 2] += np.clip(np.zeros(2), 3 - low * scale, size - 3 - high * scale)
    crop = _sample_crop(rgb, transform, size)
    # Replication gives the network a complete input. Remember which pixels
    # were padding so they cannot follow a cached face back into the frame.
    support = _camera_support(rgb.shape[:2], transform, size) if pose is not None else None
    return crop, cv2.transform(points[None], transform)[0], support


def _unit(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("Could not read the reference. Try a clearer, front-facing photo.")
    return vector / length


@dataclass
class Portrait:
    identity: np.ndarray
    parts: Parts | None = None


@dataclass
class Prediction:
    pixels: np.ndarray
    points: np.ndarray
    lighting: np.ndarray
    pose: Pose
    support: np.ndarray | None = None
    mask: np.ndarray | None = None
    _filtered: np.ndarray | None = field(default=None, init=False, repr=False)

    @property
    def size(self) -> int:
        """Coordinates of the landmarks, support mask and native lighting."""
        return self.lighting.shape[0]

    def texture(self, requested: int) -> np.ndarray:
        """Reuse the antialiased texture while preserving the full source."""
        # Round up so moving a fraction of a pixel won't trigger a new resize.
        edge = max(self.size, ((requested + 31) // 32) * 32)
        if edge >= self.pixels.shape[0]:
            return self.pixels
        if self._filtered is None or self._filtered.shape[0] != edge:
            self._filtered = cv2.resize(self.pixels, (edge, edge), interpolation=cv2.INTER_AREA)
        return self._filtered

    def face_coverage(self) -> float:
        """Fraction of the mesh in view, ignoring padding around the head."""
        if self.support is None:
            return 1.0
        samples = cv2.remap(self.support, self.points[:468, None, :], None, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        return float(samples.mean())


class Synthesizer:
    def __init__(self, device: Device = CPU) -> None:
        self.device = device
        enhance = enhancement_available()
        if device.hybrid and not enhance:
            raise DeviceError("Hybrid processing requires the local enhancer")
        self.encoder = session("arcface_w600k_r50.onnx", PROCESSING_THREADS)
        generator_device = CPU if device.hybrid else device
        self.generator = session(SWAP_MODEL, SYNTHESIS_THREADS, generator_device)
        self.enhancer = None
        if enhance:
            try:
                self.enhancer = session(ENHANCER_FILE.name, SYNTHESIS_THREADS, device)
            except DeviceError:
                raise
            except Exception:
                logging.exception("Could not load the optional face upscaler")
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Synthesis")
        self._pending: Future | None = None
        self._last_request = None

    def _descriptor(self, crop: np.ndarray) -> np.ndarray:
        tensor = crop.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1
        # Average normalized descriptors, keeping the original view dominant
        # so small pose or lighting differences do not overpower asymmetry.
        primary = _unit(self.encoder.run(None, {"input": tensor})[0])
        mirrored = _unit(self.encoder.run(None, {"input": tensor[:, :, :, ::-1].copy()})[0])
        # HyperSwap consumes the normalized ArcFace vector directly.
        return _unit(0.75 * primary + 0.25 * mirrored)

    def encode(self, rgb: np.ndarray, points: np.ndarray) -> Portrait:
        crop, _, _ = aligned_face(rgb, points, 112)
        return Portrait(self._descriptor(crop))

    def _identity(self, live: np.ndarray, portrait: Portrait, pose: Pose) -> np.ndarray:
        # Only the identity encoder needs a 112 px crop.
        # Remove a small part of the camera identity in descriptor space,
        # leaving the stored reference and the live expression untouched.
        angle = max(abs(pose.yaw), abs(pose.pitch))
        weight = min(0.3, LIVE_IDENTITY_SUPPRESSION) * np.clip((40 - angle) / 20, 0, 1)
        if weight <= 0:
            return portrait.identity
        encoder_crop = cv2.resize(live[:224, 16:240], (112, 112), interpolation=cv2.INTER_AREA)
        camera = self._descriptor(encoder_crop)
        return _unit(portrait.identity - np.float32(weight) * camera)

    def _generate(
        self, live: np.ndarray, aligned: np.ndarray, portrait: Portrait, pose: Pose,
        support: np.ndarray | None = None,
    ) -> Prediction:
        adjusted = normalize_light(live)
        tensor = adjusted.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1
        inputs = {"target": tensor, "source": self._identity(adjusted, portrait, pose)}
        generated, mask = run(self.generator, ["output", "mask"], inputs)
        if self.device.index is not None and not self.device.hybrid and GPU_IDENTITY_REFINEMENT > 0:
            # A second application reduces the live person's residual features.
            # Only the faster profile pays for a second pass on every refresh.
            inputs["target"] = np.clip(generated, -1, 1)
            refined = run(self.generator, ["output"], inputs)[0]
            generated += min(1.0, GPU_IDENTITY_REFINEMENT) * (refined - generated)
        if (generated.shape != (1, 3, SWAP_SIZE, SWAP_SIZE)
                or mask.shape != (1, 1, SWAP_SIZE, SWAP_SIZE)
                or not np.isfinite(generated).all() or not np.isfinite(mask).all()):
            raise ValueError("Invalid HyperSwap output. Verify the local model files.")
        # The model also identifies the part of the crop it synthesized.
        # Soften that boundary independently of the live landmark feather.
        mask = cv2.GaussianBlur(np.clip((mask[0, 0] - 0.12) / 0.7, 0, 1), (0, 0), 2)
        base = np.clip((generated + 1) * 0.5, 0, 1)
        rgb = np.rint(base[0].transpose(1, 2, 0) * 255).astype(np.uint8)
        lighting = cv2.addWeighted(adjusted, 1 - SKIN_TONE_MATCH, rgb, SKIN_TONE_MATCH, 0)
        # Keep landmarks and illumination in the network's native coordinates.
        # Only the texture needs to be enhanced, once per neural update.
        if self.enhancer is not None:
            try:
                enhanced = run(self.enhancer, None, {"input": base})[0]
                if self.device.index is not None:
                    # Undo the flip before averaging to suppress directional
                    # enhancement artifacts around eyebrows and facial hair.
                    flipped = run(self.enhancer, None, {"input": base[:, :, :, ::-1].copy()})[0]
                    enhanced = 0.5 * (enhanced + flipped[:, :, :, ::-1])
                # Suppress extreme light/dark streaks introduced by the
                # upscaler in hair and brows. Preserve ordinary fine detail.
                fine = enhanced[0].transpose(1, 2, 0) * 255
                coarse = cv2.resize(rgb, (fine.shape[1], fine.shape[0]), interpolation=cv2.INTER_CUBIC)
                change = cv2.cvtColor(fine - coarse, cv2.COLOR_RGB2GRAY)
                excess = change - np.clip(change, -20, 20)
                fine -= 0.8 * excess[:, :, None]
                weight = float(np.clip(ENHANCEMENT_STRENGTH, 0, 1))
                rgb = cv2.addWeighted(coarse, 1 - weight, fine, weight, 0, dtype=cv2.CV_8U)
            except DeviceError:
                raise
            except Exception:
                logging.exception("Face enhancement failed, using native resolution")
                self.enhancer = None
        if adjusted is not live:
            # Return the generated residual to camera exposure. Applying
            # corrected intensities directly would create a bright mask.
            original = cv2.cvtColor(live, cv2.COLOR_RGB2GRAY)
            corrected = cv2.cvtColor(adjusted, cv2.COLOR_RGB2GRAY)
            gain = float(np.clip(original.std() / max(1, corrected.std()), 0.05, 1.3))
            # Restore local exposure, including a shadow on just one cheek.
            # If generation leaves a pixel unchanged, this returns exactly
            # its camera value even when the exposure curve was nonlinear.
            offset = live - gain * adjusted.astype(np.float32)
            lighting = cv2.addWeighted(lighting, gain, offset, 1, 0, dtype=cv2.CV_8U)
            offset = cv2.resize(offset, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
            rgb = cv2.addWeighted(rgb, gain, offset, 1, 0, dtype=cv2.CV_8U)
        return Prediction(rgb, aligned, lighting, pose, support, mask)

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
            try:
                prediction = finished.result()
            except Exception:
                # A failed crop has no reusable texture. Retry even if the
                # next image has exactly the same expression and lighting.
                self._last_request = None
                raise
        crop, aligned, support = aligned_face(rgb, points, SWAP_SIZE, pose)
        if REUSE_STABLE_TEXTURE:
            # Compare to the last submitted image, not the preceding frame.
            # Small movements therefore accumulate and eventually refresh.
            # The live 478-point warp and full-resolution detail still run.
            sample = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
            features = aligned[[33, 133, 159, 145, 362, 263, 386, 374, 1, 61, 291, 13, 14]]
            if self._last_request is not None and support is None:
                last_portrait, last_pose, last_sample, last_features = self._last_request
                if (portrait is last_portrait and pose.distance(last_pose) < 3
                        and np.max(np.abs(features - last_features)) < 2.0
                        and cv2.norm(sample, last_sample, cv2.NORM_L1) < 3 * sample.size):
                    return prediction
            # Never substitute a cropped view for a newly visible face.
            self._last_request = (portrait, pose, sample, features) if support is None else None
        self._pending = self._pool.submit(self._generate, crop, aligned, portrait, pose, support)
        return prediction

    def reset(self) -> None:
        self._last_request = None
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def close(self) -> None:
        self.reset()
        self._pool.shutdown(wait=True, cancel_futures=True)
