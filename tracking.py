"""Head orientation and geometry checks for the live camera mesh."""

from dataclasses import dataclass
from math import atan2, degrees, hypot

import cv2
import numpy as np

from config import AUTO_LIGHTING, EXPRESSION_MOTION, TRACKING_RESPONSE
from geometry import TRIANGLES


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
    # Integer boxes can move a whole pixel on a stationary face.
    x, y = points[:468].min(axis=0)
    w, h = np.ptp(points[:468], axis=0)
    # Eye separation collapses in profile. Use the forehead/chin axis to
    # stabilize roll as the far eye disappears behind the bridge of the nose.
    across = points[263] - points[33]
    down = points[152] - points[10]
    length = max(1, np.linalg.norm(down))
    weight = np.clip((np.linalg.norm(across) / length - 0.12) / 0.24, 0, 1)
    direction = weight * across + (1 - weight) * np.float32([down[1], -down[0]]) * 0.5
    return np.float32([x, y, w, h, *points[33], *(points[33] + direction)])


# For each vertex, collect the movement of its neighbors on the face surface.
# Only use connections within a triangle, never across the open mouth.
_VERTICES = TRIANGLES.ravel()
_NEIGHBORS = np.roll(TRIANGLES, 1, axis=1).ravel()
_COUNTS = np.maximum(np.bincount(_VERTICES, minlength=468), 1)[:, None]


def stabilize_mesh(measured: np.ndarray, predicted: np.ndarray,
                   features: list[list[int]]) -> np.ndarray:
    """Filter small errors after compensating for measured head motion."""
    size = max(1, np.linalg.norm(predicted[10] - predicted[152]))
    delta = measured - predicted
    # A mistracked point can pull a cheek or a lip across the face. Correct
    # isolated spikes, but keep changes shared by a moving group of points.
    neighbors = np.stack([np.bincount(_VERTICES, delta[_NEIGHBORS, axis], minlength=468)
                          for axis in range(3)], axis=1) / _COUNTS
    error = np.linalg.norm(delta[:468] - neighbors, axis=1)
    # Do not spread one bad measurement to its stationary neighbors.
    spikes = np.flatnonzero((error > size * 0.045) &
                            (np.linalg.norm(delta[:468], axis=1) > np.linalg.norm(neighbors, axis=1)))
    delta[spikes] = neighbors[spikes]

    # Slow down subpixel fluctuations. A genuine change of expression quickly
    # takes full weight, even when just one lid or lip starts moving.
    motion = np.linalg.norm(delta[:, :2], axis=1) / size
    floor = float(np.clip(TRACKING_RESPONSE, 0.05, 1))
    weight = floor + (1 - floor) * np.minimum(1, (motion / 0.022) ** 2)
    for ids in features:
        # A blink or syllable can move just one half of a contour. Let the
        # faster half set its response instead of averaging in a still lid.
        if len(ids) in (16, 20):
            speeds = motion[ids].reshape(2, -1)
            speed = np.sqrt(np.max(np.mean(speeds * speeds, axis=1)))
            threshold = EXPRESSION_MOTION
        elif len(ids) == 5:
            # Iris points move together during a glance. Average their
            # direction to reject independent landmark shimmer.
            speed = np.linalg.norm(delta[ids, :2].mean(axis=0)) / size
            threshold = EXPRESSION_MOTION * 0.65
        else:
            speed = np.sqrt(np.mean(motion[ids] ** 2))
            threshold = 0.012
        response = floor + (1 - floor) * min(1, (speed / max(threshold, 1e-5)) ** 2)
        weight[ids] = np.maximum(weight[ids], response)
    result = predicted + weight[:, None] * delta
    # Depth is noisier than image position. Smooth it independently so the
    # selected head angle stays steady without delaying a deliberate turn.
    depth_speed = np.mean(np.abs(delta[:468, 2])) / size
    result[:, 2] = predicted[:, 2] + max(floor, min(1, depth_speed / 0.018)) * delta[:, 2]
    return result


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
    # Restrict the optical-flow pyramids to the head and a motion margin.
    # Keep the same origin in both frames and restore camera coordinates
    # before fitting the transform, including when a cheek is clipped.
    h, w = old.shape
    margin = max(48, int(np.ptp(start, axis=0).max() * 0.35))
    x, y, width, height = cv2.boundingRect(start)
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(w, x + width + margin), min(h, y + height + margin)
    if right - left < 32 or bottom - top < 32:
        return None
    old, new = old[top:bottom, left:right], new[top:bottom, left:right]
    origin = np.float32([left, top])
    start -= origin
    finish, ok, err = cv2.calcOpticalFlowPyrLK(old, new, start, None, maxLevel=2)
    back, seen, _ = cv2.calcOpticalFlowPyrLK(new, old, finish, None, maxLevel=2)
    consistent = np.linalg.norm(start - back, axis=1) < 1.8
    good = (ok[:, 0] != 0) & (seen[:, 0] != 0) & consistent & (err[:, 0] < 25)
    if good.sum() < 10:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(start[good] + origin, finish[good] + origin)
    if transform is None or inliers.sum() < max(9, 0.60 * good.sum()):
        return None
    scale = np.linalg.norm(transform[0, :2])
    if not 0.86 < scale < 1.16:
        return None
    moved = mesh.copy()
    moved[:, :2] = cv2.transform(mesh[None, :, :2], transform)[0]
    moved[:, 2] *= scale
    return moved
