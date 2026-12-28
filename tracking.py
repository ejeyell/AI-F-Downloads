"""Head orientation and geometry checks for the live camera mesh."""

from dataclasses import dataclass
from math import atan2, degrees, hypot

import cv2
import numpy as np

from config import AUTO_LIGHTING


@dataclass(frozen=True)
class Pose:
    yaw: float
    pitch: float

    def distance(self, other: "Pose") -> float:
        return hypot(self.yaw - other.yaw, self.pitch - other.pitch)


def _inclination(vector: np.ndarray) -> float:
    return degrees(atan2(vector[2], hypot(vector[0], vector[1])))


def head_pose(mesh: np.ndarray) -> Pose | None:
    """Estimate relative turns from depth in the same units as the image axes."""
    if not np.isfinite(mesh).all():
        return None
    eyes = mesh[263] - mesh[33]
    cheeks = mesh[454] - mesh[234]
    vertical = mesh[10] - mesh[152]
    face_height = np.linalg.norm(vertical)
    if face_height < 30 or not 0.32 < np.linalg.norm(eyes) / face_height < 0.78:
        return None
    # A collapsed or reversed mesh would map one side of the face over the other.
    signed_area = eyes[1] * vertical[0] - eyes[0] * vertical[1]
    if signed_area < 0.045 * face_height ** 2:
        return None
    yaw = (_inclination(eyes) + _inclination(cheeks)) / 2
    # The chin typically sits slightly behind the forehead in a frontal mesh.
    pitch = _inclination(vertical) + 10
    if abs(yaw) > 84 or abs(pitch) > 72:
        return None
    return Pose(yaw, pitch)


def tracking_box(points: np.ndarray) -> np.ndarray:
    """Recenter the mesh crop even when the detector loses a turned face."""
    x, y, w, h = cv2.boundingRect(points[:468])
    # Eye separation collapses in profile. Use the forehead/chin axis to
    # stabilize roll as the far eye disappears behind the bridge of the nose.
    across = points[263] - points[33]
    down = points[152] - points[10]
    length = max(1, np.linalg.norm(down))
    weight = np.clip((np.linalg.norm(across) / length - 0.12) / 0.24, 0, 1)
    direction = weight * across + (1 - weight) * np.float32([down[1], -down[0]]) * 0.5
    return np.float32([x, y, w, h, *points[33], *(points[33] + direction)])


def normalize_light(rgb: np.ndarray, *, local: bool = False) -> np.ndarray:
    """Recover contrast in an inference crop, leaving normal exposures alone."""
    if not AUTO_LIGHTING:
        return rgb
    small = cv2.resize(rgb, (48, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    low, mid, high = np.percentile(gray, (2, 50, 98))
    if not local and low < 105 and 54 <= mid <= 195 and high - low > 86:
        return rgb
    # Expand usable intensity values with bounded gain. A uniform frame
    # has no detail to recover, and expanding noise can create false faces.
    if high - low < 4:
        return rgb
    levels = np.arange(256, dtype=np.float32)
    black = max(0, low - 0.12 * (high - low))
    gain = min(10, 238 / max(1, high - black))
    scaled = np.clip((levels - black) * gain / 255, 0, 1)
    gamma = np.clip(np.log(0.46) / np.log(np.clip(scaled[int(mid)], 0.03, 0.97)), 0.55, 1.8)
    curve = np.rint(255 * scaled ** gamma).astype(np.uint8)
    corrected = cv2.LUT(rgb, curve)
    if local:
        # Use local luminance contrast on the recovery pass for backlighting
        # or when one side of the face is in shadow.
        luma = cv2.cvtColor(corrected, cv2.COLOR_RGB2GRAY)
        lifted = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(6, 6)).apply(luma)
        corrected = cv2.cvtColor(lifted, cv2.COLOR_GRAY2RGB)
    return corrected


def follow_motion(old: np.ndarray, new: np.ndarray, mesh: np.ndarray) -> np.ndarray | None:
    """Use verified optical flow for a short gap between real detections."""
    if old.shape != new.shape:
        return None
    ids = [10, 67, 297, 70, 105, 107, 336, 334, 300, 33, 133, 263, 362,
           168, 1, 98, 327, 234, 454, 50, 280, 61, 291, 152, 172, 397, 4, 195]
    start = mesh[ids, :2].copy()
    finish, ok, err = cv2.calcOpticalFlowPyrLK(old, new, start, None, maxLevel=2)
    back, seen, _ = cv2.calcOpticalFlowPyrLK(new, old, finish, None, maxLevel=2)
    consistent = np.linalg.norm(start - back, axis=1) < 1.8
    good = (ok[:, 0] != 0) & (seen[:, 0] != 0) & consistent & (err[:, 0] < 25)
    if good.sum() < 10:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(start[good], finish[good])
    if transform is None or inliers.sum() < max(9, 0.60 * good.sum()):
        return None
    scale = np.linalg.norm(transform[0, :2])
    if not 0.86 < scale < 1.16:
        return None
    moved = mesh.copy()
    moved[:, :2] = cv2.transform(mesh[None, :, :2], transform)[0]
    moved[:, 2] *= scale
    return moved
