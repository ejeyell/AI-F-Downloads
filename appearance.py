"""Local hair, skin and wardrobe matching for the tracked person."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from time import monotonic

import cv2
import numpy as np

from config import COLOR_TRANSFER, MODEL_DIR, SEGMENT_INTERVAL
from inference import session
from tracking import Pose, normalize_light


MODEL = MODEL_DIR / "selfie_multiclass.onnx"
SIDE = 256
HAIR, BODY, SKIN, CLOTHES = 1, 2, 3, 4
ANCHORS = [10, 67, 297, 127, 356, 234, 454, 172, 397, 152]


@dataclass
class Parts:
    anchors: np.ndarray
    masks: np.ndarray
    colors: dict[int, np.ndarray]
    image: np.ndarray


def _sample(rgb, points):
    image = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    scale = np.float32([SIDE / rgb.shape[1], SIDE / rgb.shape[0]])
    return image, points[ANCHORS] * scale


def _transform(source, target):
    # One rotation and one scale keep hair detail from stretching on turns.
    a = source.mean(axis=0)
    b = target.mean(axis=0)
    x, y = (source - a).T
    u, v = (target - b).T
    norm = max(1, x @ x + y @ y)
    c, s = (x @ u + y @ v) / norm, (x @ v - y @ u) / norm
    rotation = np.float32([[c, -s], [s, c]])
    return np.column_stack((rotation, b - rotation @ a))


def _warp(image, matrix):
    return cv2.warpAffine(image, matrix, (SIDE, SIDE))


def _parts(image, anchors, logits):
    labels = logits.argmax(axis=2)
    # Only include the connected subject under the tracked face.
    _, components = cv2.connectedComponents((labels != 0).astype(np.uint8))
    x, y = np.clip(anchors.mean(axis=0).round().astype(int), 0, SIDE - 1)
    subject = components[y, x]
    if not subject:
        return None
    foreground = (components == subject).astype(np.uint8)
    labels[foreground == 0] = 0
    confidence = np.exp(logits - logits.max(axis=2, keepdims=True))
    confidence /= confidence.sum(axis=2, keepdims=True)
    masks = np.zeros((SIDE, SIDE, 4), np.float32)
    colors = {}
    for part in (HAIR, BODY, SKIN, CLOTHES):
        selected = (labels == part) & (confidence[:, :, part] > 0.45)
        if selected.sum() < 80:
            continue
        colors[part] = np.median(image[selected], axis=0).astype(np.float32)
        masks[:, :, part - 1] = selected * np.clip((confidence[:, :, part] - 0.45) * 3, 0, 1)
    if SKIN not in colors:
        return None
    # Blend between materials inside the subject. A symmetric blur alone
    # leaks hair/skin color onto the background and leaves a straight line
    # when an older mask moves away from the edge of the frame.
    masks = cv2.GaussianBlur(masks, (5, 5), 1.0)
    padded = cv2.copyMakeBorder(foreground, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    fade = np.clip((distance - 1) / 3, 0, 1)
    masks *= (fade * fade * (3 - 2 * fade))[:, :, None]
    return Parts(anchors, masks, colors, image)


def _relative_tone(color, face):
    # Express a material relative to the face in the same photograph.
    # This attenuates differences in the two cameras' white balance.
    return (color + 12) / (face + 12)


def transfer(rgb, points, pose: Pose, reference: Parts, live: Parts, mode: str):
    """Move a low-resolution color field with the head, preserving fine detail."""
    image, anchors = _sample(rgb, points)
    movement = _transform(live.anchors, anchors)
    if not 0.7 < np.linalg.norm(movement[0, :2]) < 1.4:
        return
    masks = _warp(live.masks, movement)
    # Suppress stale pixels after motion, particularly at the hair silhouette.
    error = cv2.cvtColor(cv2.absdiff(image, _warp(live.image, movement)), cv2.COLOR_RGB2GRAY)
    trust = np.clip((60 - error.astype(np.float32)) / 44, 0, 1)
    shifts = np.zeros((3, 4), np.float32)
    skin = live.colors[SKIN]
    ref_skin = reference.colors[SKIN]
    # Hair or skin adjustments should never light up a dark room or
    # draw a colored silhouette over an almost completely white frame.
    brightness = float(skin.mean())
    exposure = max(0.0, min(1.0, brightness / 65, (255 - brightness) / 36))
    for part in (HAIR, SKIN, BODY, CLOTHES):
        if part not in reference.colors or part not in live.colors:
            continue
        if mode == "Head" and part in (BODY, CLOTHES):
            continue
        if part in (BODY, SKIN):
            shift = np.clip(ref_skin - skin, -38, 38) * 0.55
        else:
            tone = _relative_tone(reference.colors[part], ref_skin)
            shift = np.clip(tone * (skin + 12) - 12 - live.colors[part], -85, 85)
        shifts[:, part - 1] = shift

    # Combine the four masks in one pass instead of allocating a full
    # color image for each material on every camera frame.
    correction = cv2.transform(masks, shifts)

    if HAIR in reference.colors and HAIR in live.colors:
        # Add only the reference hair's local strand contrast, restricted to
        # both hair masks. Fade the frontal pattern out on deep side views.
        alignment = _transform(reference.anchors, anchors)
        gray = cv2.cvtColor(reference.image, cv2.COLOR_RGB2GRAY)
        strands = cv2.subtract(gray, cv2.GaussianBlur(gray, (7, 7), 1.5), dtype=cv2.CV_32F)
        strands = np.clip(strands, -25, 25) * reference.masks[:, :, HAIR - 1]
        strength = max(0, 1 - max(abs(pose.yaw), abs(pose.pitch)) / 55)
        texture = _warp(strands, alignment) * masks[:, :, HAIR - 1]
        detail = strength * texture
        correction += cv2.merge((detail, detail, detail))

    gain = trust * COLOR_TRANSFER * exposure
    correction *= cv2.merge((gain, gain, gain))
    field = cv2.resize(correction, (rgb.shape[1], rgb.shape[0]))
    cv2.add(rgb, field, dst=rgb, dtype=cv2.CV_8U)


class Appearance:
    """One bounded background job, independent of the swap generator."""

    def __init__(self):
        self.model = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Segmentation")
        self.pending = self.live = None
        self.started = 0.0
        self.enabled = MODEL.is_file()

    def _segment(self, image, anchors):
        if self.model is None:
            self.model = session(MODEL.name, 1)
        tensor = normalize_light(image)[None].astype(np.float32) / 255
        logits = self.model.run(None, {"input_29": tensor})[0][0]
        return _parts(image, anchors, logits)

    def prepare(self, image, points):
        if self.enabled:
            try:
                return self._segment(*_sample(image, points))
            except Exception:
                logging.exception("Could not read the portrait's hair and clothing")
                self.enabled = False
        return None

    def apply(self, rgb, points, pose, reference, mode):
        if not self.enabled or mode == "Face" or reference is None:
            return
        if self.pending is not None and self.pending.done():
            try:
                self.live = self.pending.result()
            except Exception:
                logging.exception("Segmentation unavailable, retaining face swap")
                self.enabled = False
                return
            self.pending = None
        elapsed = monotonic() - self.started
        if elapsed > max(1.0, 3 * SEGMENT_INTERVAL):
            self.live = None
        if self.pending is None and elapsed >= SEGMENT_INTERVAL:
            self.pending = self.pool.submit(self._segment, *_sample(rgb, points))
            self.started = monotonic()
        if self.live is not None:
            transfer(rgb, points, pose, reference, self.live, mode)

    def reset(self):
        if self.pending is not None:
            self.pending.cancel()
        self.pending = self.live = None
        self.started = 0.0

    def close(self):
        self.reset()
        self.pool.shutdown(wait=True, cancel_futures=True)
