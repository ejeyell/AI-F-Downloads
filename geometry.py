"""MediaPipe surface correspondence for wide head turns and mirrored detection."""

import cv2
import numpy as np

from config import MODEL_DIR


# Each contour starts at a corner. Upper and lower midpoints are one
# quarter and three quarters of the way around it.
EYES = [
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
]
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402,
              317, 14, 87, 178, 88, 95]


def _topology() -> tuple[np.ndarray, np.ndarray]:
    # The canonical mesh is symmetric. Use the actual vertex correspondence,
    # not a reversal of the landmark list, for a reflected camera view.
    lines = (MODEL_DIR / "canonical_face_model.obj").read_text(encoding="ascii").splitlines()
    vertices = [tuple(map(float, line.split()[1:])) for line in lines if line.startswith("v ")]
    lookup = {xyz: i for i, xyz in enumerate(vertices)}
    mirror = [lookup[-x, y, z] for x, y, z in vertices]
    # The iris centers and four rim points per eye are extra mesh outputs.
    mirror.extend([473, 476, 475, 474, 477, 468, 471, 470, 469, 472])
    triangles = [[int(field.split("/")[0]) - 1 for field in line.split()[1:]]
                 for line in lines if line.startswith("f ")]
    return np.asarray(mirror), np.asarray(triangles, np.int32)


MIRROR, TRIANGLES = _topology()


def reflect(points: np.ndarray, width: int) -> np.ndarray:
    restored = points[MIRROR].copy()
    restored[:, 0] = width - 1 - restored[:, 0]
    return restored


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def surface_map(target: np.ndarray, source: np.ndarray, size: tuple[int, int],
                depth: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Project only surface triangles visible in both views onto the live mesh."""
    width, height = size
    # Rasterize UV coordinates on a compact grid. The final texture is
    # sampled at camera resolution, including when the face fills the frame.
    side = 96
    grid = (target + 0.5) * np.float32([side / width, side / height]) - 0.5
    dst, src = grid[TRIANGLES], source[TRIANGLES]
    e1, e2 = dst[:, 1] - dst[:, 0], dst[:, 2] - dst[:, 0]
    area = _cross(e1, e2)
    source_area = _cross(src[:, 1] - src[:, 0], src[:, 2] - src[:, 0])
    # Image y points down, so front-facing triangles have negative area.
    visible = (area < -0.05) & (source_area < -0.025)
    if visible.sum() < 80:
        return None
    # A sliver of nearly hidden skin cannot supply a whole cheek on a turn.
    # Compare each triangle to the typical magnification of this same view.
    ratio = source_area / np.minimum(area, -0.05)
    typical = np.median(ratio[visible])
    visible &= (ratio > typical / 6) & (ratio < typical * 6)
    low = np.clip(np.ceil(dst.min(axis=1)), 0, side).astype(np.int32)
    high = np.clip(np.floor(dst.max(axis=1)) + 1, 0, side).astype(np.int32)
    spans = np.maximum(high - low, 0)
    counts = spans[:, 0] * spans[:, 1] * visible
    if not 0 < counts.sum() < 20 * side * side:
        return None
    # Resolve the visible cheek and nose in front of the distant cheek.
    order = np.arange(len(dst))
    if depth is not None:
        order = np.argsort(depth[TRIANGLES].mean(axis=1))[::-1]
    idx = np.repeat(order, counts[order])
    starts = np.cumsum(counts[order]) - counts[order]
    offset = np.arange(idx.size) - np.repeat(starts, counts[order])
    x = low[idx, 0] + offset % spans[idx, 0]
    y = low[idx, 1] + offset // spans[idx, 0]
    d = np.column_stack((x, y)).astype(np.float32) - dst[idx, 0]
    u = _cross(d, e2[idx]) / area[idx]
    v = _cross(e1[idx], d) / area[idx]
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    if inside.sum() < side * side * 0.08:
        return None
    tri = src[idx[inside]]
    uv = tri[:, 0] + u[inside, None] * (tri[:, 1] - tri[:, 0])
    uv += v[inside, None] * (tri[:, 2] - tri[:, 0])
    field = np.zeros((side, side, 3), np.float32)
    field[y[inside], x[inside], :2] = uv
    field[y[inside], x[inside], 2] = 1
    # Neighboring output pixels can belong to opposite sides of the nose.
    # A blur across that jump would sample the hidden cheek and draw a dark
    # streak through the profile. Exclude both sides before interpolation.
    breaks = np.zeros((side, side), bool)
    for a, b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        step = field[a] - field[b]
        jump = (step[:, :, 2] == 0) & (step[:, :, 0] ** 2 + step[:, :, 1] ** 2 > 16 * typical)
        breaks[a] |= jump
        breaks[b] |= jump
    field[breaks] = 0
    # Normalize at holes and outer edges so missing samples never drag
    # texture toward (0, 0). Fade to the camera at occlusion boundaries.
    # Interpolate the weighted coordinates and their coverage together.
    # Dividing earlier lets a missing neighbor pull the texture to a corner.
    field = cv2.resize(cv2.GaussianBlur(field, (3, 3), 0.65), size)
    field[:, :, :2] /= np.maximum(field[:, :, 2:], 1e-5)
    alpha = np.clip((field[:, :, 2] - 0.45) / 0.55, 0, 1)
    return np.ascontiguousarray(field[:, :, :2]), alpha
