"""Head orientation and geometry checks for the live camera mesh."""

from dataclasses import dataclass
from math import atan2, degrees, hypot

import cv2
import numpy as np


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
    if signed_area < 0.13 * face_height ** 2:
        return None
    yaw = (_inclination(eyes) + _inclination(cheeks)) / 2
    # The chin typically sits slightly behind the forehead in a frontal mesh.
    pitch = _inclination(vertical) + 10
    if abs(yaw) > 73 or abs(pitch) > 58:
        return None
    return Pose(yaw, pitch)


def tracking_box(points: np.ndarray) -> np.ndarray:
    """Recenter the mesh crop even when the detector loses a turned face."""
    x, y, w, h = cv2.boundingRect(points[:468])
    return np.float32([x, y, w, h, *points[33], *points[263]])
