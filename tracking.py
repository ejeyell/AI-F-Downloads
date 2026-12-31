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
    eye_span = np.linalg.norm(eyes) / max(1, face_height)
    if face_height < 30 or not 0.23 < eye_span < 0.78:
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
    # Landmark depth often flattens when the far eye disappears. Estimate
    # the same turn independently from the nose's horizontal offset divided
    # by the foreshortened eye and cheek spans. The depth/span ratios come
    # from the neutral canonical mesh. Project perpendicular to head roll.
    across = np.float32([-vertical[1], vertical[0]])

    def projected_yaw(left: int, right: int, ratio: float) -> float:
        a, b = mesh[left, :2], mesh[right, :2]
        offset = mesh[1, :2] - (a + b) * 0.5
        return degrees(atan2(offset @ across, ratio * ((b - a) @ across)))

    confirmed_profile = False
    if abs(yaw) > 8 and abs(pitch) < 48:
        eye_angle = projected_yaw(33, 263, 0.484)
        cheek_angle = projected_yaw(234, 454, 0.647)
        estimate = 0.8 * eye_angle + 0.2 * cheek_angle
        confirmed_profile = (abs(yaw) > 25 and yaw * estimate > 0 and
                             abs(estimate) > 48 and abs(eye_angle - cheek_angle) < 18)
        # A lone nose spike, high pitch or reversed triangle must not
        # be able to force a profile view.
        if yaw * eye_angle > 0 and yaw * cheek_angle > 0 and abs(estimate) > abs(yaw):
            confidence = min(1, (abs(yaw) - 8) / 14, (48 - abs(pitch)) / 18,
                             max(0, (30 - abs(eye_angle - cheek_angle)) / 12))
            yaw += confidence * max(-22, min(22, estimate - yaw))
            yaw = max(-84, min(84, yaw))
    if eye_span <= 0.32 and not confirmed_profile:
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
# Use mesh connectivity rather than the numerical order of the landmarks.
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


FLOW_ANCHORS = np.array([
    10, 67, 297, 70, 105, 107, 336, 334, 300, 33, 133, 263, 362, 168,
    1, 98, 327, 234, 454, 50, 280, 61, 291, 152, 172, 397, 4, 195,
])


def _turn_from_flow(mesh: np.ndarray, ids: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Fit a scaled 3D rotation to reliable 2D tracks during a quick turn."""
    # A flat similarity transform makes the tip of the nose move with the
    # cheek. Depth lets them move at different speeds, including on a frame
    # where the landmark detector cannot find a profile through motion blur.
    anchors = mesh[ids]
    height = np.linalg.norm(mesh[10] - mesh[152])
    if len(ids) < 12 or height < 30:
        return None
    keep = np.ones(len(ids), bool)
    for _ in range(2):
        center = anchors[keep].mean(axis=0)
        origin = target[keep].mean(axis=0)
        source = anchors[keep] - center
        rows, _, _, spread = np.linalg.lstsq(source, target[keep] - origin, rcond=None)
        if spread[-1] < 0.065 * height:
            return None
        # Orthogonal rows and a common scale rule out shear and stretching.
        u, lengths, vt = np.linalg.svd(rows.T, full_matrices=False)
        axes = u @ vt
        scale = lengths.mean()
        if not 0.86 < scale < 1.16 or lengths[1] < 0.80 * lengths[0]:
            return None
        normal = np.cross(axes[0], axes[1])
        if normal[2] < 0.76:
            return None
        delta = (anchors - center) @ axes.T * scale + origin - target
        error = np.linalg.norm(delta, axis=1)
        keep = error < max(2.0, height * 0.018)
        if keep.sum() < max(10, 0.72 * len(ids)):
            return None
    if normal[2] > 0.999 or np.median(error) > max(1.4, 0.012 * height):
        return None
    rotation = np.vstack((axes, normal))
    moved = (mesh - center) @ rotation.T * scale
    moved += np.float32([*origin, center[2] * scale])
    return moved if head_pose(moved) is not None else None


def follow_motion(old: np.ndarray, new: np.ndarray, mesh: np.ndarray) -> np.ndarray | None:
    """Use verified optical flow for a short gap between real detections."""
    if old.shape != new.shape:
        return None
    start = mesh[FLOW_ANCHORS, :2].copy()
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
    source, target = start[good] + origin, finish[good] + origin
    transform, inliers = cv2.estimateAffinePartial2D(source, target)
    if transform is None:
        return None
    error = np.linalg.norm(cv2.transform(source[None], transform)[0] - target, axis=1)
    # Keep the cheap rigid fit on a steady face. Try depth only if the
    # rigid fit leaves systematic motion across several landmarks.
    if np.count_nonzero(error > 1.6) >= 5:
        indices = FLOW_ANCHORS[good]
        turn = _turn_from_flow(mesh, indices, target)
        if turn is not None:
            corrected = np.linalg.norm(turn[indices, :2] - target, axis=1)
            if np.median(corrected) < 0.75 * np.median(error):
                return turn
    if inliers.sum() < max(9, 0.60 * good.sum()):
        return None
    scale = np.linalg.norm(transform[0, :2])
    if not 0.86 < scale < 1.16:
        return None
    moved = mesh.copy()
    moved[:, :2] = cv2.transform(mesh[None, :, :2], transform)[0]
    moved[:, 2] *= scale
    return moved
