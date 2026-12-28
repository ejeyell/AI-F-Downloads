"""Offline face detection, landmark alignment and portrait blending."""

from time import monotonic

import cv2
import numpy as np
from PySide6.QtGui import QImage

from config import (
    DETECTION_INTERVAL,
    FACE_CONFIDENCE,
    FACE_EDGE_FEATHER,
    FACE_SHARPNESS,
    LIGHTING_RADIUS,
    LIVE_DETECTION_SIZE,
    LIVE_TEXTURE,
    MAX_POSE_DIFFERENCE,
    MIN_REFERENCE_FACE_WIDTH,
    MODEL_DIR,
    PHOTO_DETECTION_SIZE,
    POSE_CACHE_SIZE,
    PREDICTION_FADE_MS,
    PROCESSING_THREADS,
)
from synthesis import Portrait, Prediction, Synthesizer, cpu_session
from tracking import Pose, head_pose, tracking_box


# MediaPipe landmark indices around the outline, brows, eyes, nose and lips.
OUTLINE = [10, 109, 67, 127, 234, 172, 136, 150, 176, 152, 400, 379, 365, 397,
           454, 356, 297, 338]
BROW_ARCS = [[70, 63, 105, 66, 107], [336, 296, 334, 293, 300]]
BROWS = BROW_ARCS[0] + BROW_ARCS[1]
# Each contour starts at a corner, with the upper and lower midpoints at
# one-quarter and three-quarters of the way around it.
EYES = [
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
]
IRISES = [[468, 469, 470, 471, 472], [473, 474, 475, 476, 477]]
NOSE = [168, 6, 195, 4, 1, 2, 98, 97, 326, 327, 64, 294]
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402,
              317, 14, 87, 178, 88, 95]
OUTER_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405,
              314, 17, 84, 181, 91, 146]
FEATURES = [*EYES, *IRISES, INNER_LIPS, OUTER_LIPS, NOSE]
# Use the lid contours for geometry. Moving an iris must not pull the
# surrounding eyelids or the nose along with it.
ANCHORS = (OUTLINE + BROWS + EYES[0] + EYES[1] + OUTER_LIPS
           + INNER_LIPS + NOSE + [50, 280])


def rgb_pixels(image: QImage) -> np.ndarray:
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    rows = np.frombuffer(rgb.constBits(), np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
    return rows[:, :rgb.width() * 3].reshape(rgb.height(), rgb.width(), 3).copy()


class FaceEngine:
    def __init__(self) -> None:
        cv2.setNumThreads(PROCESSING_THREADS)
        self.detector = cv2.FaceDetectorYN.create(
            str(MODEL_DIR / "yunet.onnx"), "", (LIVE_DETECTION_SIZE,) * 2, FACE_CONFIDENCE
        )
        self.mesh = cpu_session("face_landmarks_detector.onnx", PROCESSING_THREADS)
        self.input_name = self.mesh.get_inputs()[0].name
        self.synthesizer: Synthesizer | None = None
        self._portrait: Portrait | None = None
        self._previous: np.ndarray | None = None
        self._views: list[Prediction] = []
        self._tracked_frames = 0
        self._prediction: Prediction | None = None
        self._transition: Prediction | None = None
        self._updated = 0.0
        self._last_seen = 0.0

    def _detect(self, pixels: np.ndarray, size: int) -> list[np.ndarray]:
        height, width = pixels.shape[:2]
        scale = size / max(width, height)
        scaled = cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))))
        square = np.zeros((size, size, 3), np.uint8)
        square[:scaled.shape[0], :scaled.shape[1]] = cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR)
        self.detector.setInputSize((size, size))
        _, faces = self.detector.detect(square)
        if faces is None:
            return []
        return [face[:14] / scale for face in faces]

    def _mesh(
        self, pixels: np.ndarray, face: np.ndarray, min_presence: float = 0.0
    ) -> np.ndarray | None:
        x, y, width, height, left_x, left_y, right_x, right_y = face[:8]
        center = (float(x + width / 2), float(y + height / 2))
        angle = np.degrees(np.arctan2(right_y - left_y, right_x - left_x))
        # Fit the complete face and a margin in the model's upright 256 px crop.
        scale = 256 / (1.5 * max(width, height, 1))
        matrix = cv2.getRotationMatrix2D(center, float(angle), scale)
        matrix[:, 2] += 128 - np.array(center)
        crop = cv2.warpAffine(pixels, matrix, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        inputs = {self.input_name: crop[None].astype(np.float32) / 255}
        coordinates, presence = self.mesh.run(["Identity", "Identity_1"], inputs)
        if presence.item() < min_presence or not np.isfinite(coordinates).all():
            return None
        points = coordinates.reshape(-1, 3)
        xy = cv2.transform(points[None, :, :2], cv2.invertAffineTransform(matrix))[0]
        return np.column_stack((xy, points[:, 2] / scale))

    def _live_mesh(self, pixels: np.ndarray) -> np.ndarray | None:
        previous = self._previous
        if previous is not None and self._tracked_frames < DETECTION_INTERVAL:
            mesh = self._mesh(pixels, tracking_box(previous), min_presence=2.0)
            if mesh is not None and head_pose(mesh) is not None:
                self._tracked_frames += 1
                return mesh

        self._tracked_frames = 0
        faces = self._detect(pixels, LIVE_DETECTION_SIZE)
        if faces:
            face = max(faces, key=lambda candidate: candidate[2] * candidate[3])
            mesh = self._mesh(pixels, face)
            if mesh is not None:
                return mesh
        if previous is not None:
            return self._mesh(pixels, tracking_box(previous), min_presence=2.0)
        # A larger input can reacquire profiles and faces tilted away from the lens.
        faces = self._detect(pixels, PHOTO_DETECTION_SIZE)
        if not faces:
            return None
        face = max(faces, key=lambda candidate: candidate[2] * candidate[3])
        return self._mesh(pixels, face)

    def prepare(self, image: QImage) -> Portrait:
        pixels = rgb_pixels(image)
        faces = self._detect(pixels, PHOTO_DETECTION_SIZE)
        if not faces:
            raise ValueError("No face found. Choose a well-lit, front-facing portrait.")
        if len(faces) > 1:
            raise ValueError("Several faces found. Crop the photo to one person.")
        face = faces[0]
        if face[2] < MIN_REFERENCE_FACE_WIDTH:
            raise ValueError("Face too small. Choose a closer portrait or crop around the face.")
        mesh = self._mesh(pixels, face)
        if mesh is None or not faces_forward(mesh[:, :2]):
            raise ValueError("Choose a straight-on photo with both eyes and the mouth visible.")
        points = mesh[:, :2]
        outline = points[OUTLINE]
        if np.any(outline < 0) or np.any(outline >= [image.width(), image.height()]):
            raise ValueError("Face cut off. Include the whole forehead and chin.")
        if self.synthesizer is None:
            self.synthesizer = Synthesizer()
        return self.synthesizer.encode(pixels, points)

    def reset(self) -> None:
        self._portrait = None
        self._previous = None
        self._views.clear()
        self._tracked_frames = 0
        self._prediction = None
        self._transition = None
        if self.synthesizer is not None:
            self.synthesizer.reset()

    def close(self) -> None:
        if self.synthesizer is not None:
            self.synthesizer.close()

    def _track(self, points: np.ndarray) -> np.ndarray:
        now = monotonic()
        if self._previous is not None:
            old_size = np.linalg.norm(self._previous[10] - self._previous[152])
            size = np.linalg.norm(points[10] - points[152])
            motion = np.linalg.norm(points - self._previous, axis=1, keepdims=True) / max(1, size)
            if motion[1, 0] > 0.55 or not 0.6 * old_size < size < 1.65 * old_size:
                self.reset()
            else:
                # Let each lid, iris, lip and the nose respond together. Otherwise
                # the slow points lag behind their neighbors during speech/blinks.
                weight = np.clip(0.35 + 32 * motion, 0.35, 1)
                for ids in FEATURES:
                    response = min(1.0, 0.45 + 65 * float(motion[ids].mean()))
                    weight[ids] = np.maximum(weight[ids], response)
                points = self._previous + weight * (points - self._previous)
        self._last_seen = now
        self._previous = points
        return points

    def _accept_prediction(self, fresh: Prediction) -> None:
        # Locate the synthesized features themselves. Their positions can
        # differ from the webcam's, even in the same aligned crop.
        # Sample the enhanced texture directly. Transform pixel centers back
        # to the same 128 px coordinate system as the lighting and warp.
        ratio = fresh.pixels.shape[0] / 128
        box = tracking_box((fresh.points + 0.5) * ratio - 0.5)
        generated = self._mesh(fresh.pixels, box)
        if generated is not None:
            features = (generated[:, :2] + 0.5) / ratio - 0.5
            fresh.points = expression_points(fresh.points, features)
        # A slow prediction belongs to the view that requested it. It can be
        # useful when the person turns back, even if it no longer fits now.
        others = [view for view in self._views if view.pose.distance(fresh.pose) > 8]
        self._views = [fresh, *others][:max(1, POSE_CACHE_SIZE)]

    def _select_view(self, pose: Pose) -> Prediction | None:
        if not self._views:
            return None
        best = min(self._views, key=lambda view: view.pose.distance(pose))
        distance = best.pose.distance(pose)
        if distance >= MAX_POSE_DIFFERENCE:
            self._prediction = self._transition = None
            return None
        current = self._prediction
        if current is not None and any(view is current for view in self._views):
            # Hysteresis prevents flickering at the midpoint between two views.
            if current.pose.distance(pose) < min(distance + 4, MAX_POSE_DIFFERENCE):
                return current
        if best is not current:
            self._transition = current
            self._updated = monotonic()
            self._prediction = best
        return best

    def apply(self, image: QImage, portrait: Portrait) -> tuple[QImage, str]:
        pixels = rgb_pixels(image)
        if self._portrait is not portrait or monotonic() - self._last_seen > 0.5:
            self.reset()
        mesh = self._live_mesh(pixels)
        if mesh is None:
            return image, "Looking for a face"
        pose = head_pose(mesh)
        if pose is None:
            return image, "Reacquiring face"
        points = self._track(mesh[:, :2].copy())
        self._portrait = portrait
        fresh = self.synthesizer.update(pixels, points, portrait, pose)
        if fresh is not None:
            self._accept_prediction(fresh)
        prediction = self._select_view(pose)
        if prediction is None:
            return image, "Matching angle…" if self._views else "Preparing face…"
        elapsed_ms = (monotonic() - self._updated) * 1000
        if elapsed_ms >= PREDICTION_FADE_MS:
            self._transition = None
        mix = min(1.0, elapsed_ms / max(1, PREDICTION_FADE_MS))
        if not blend_face(pixels, points, prediction, pose, self._transition, mix):
            return image, "Reacquiring face"
        result = QImage(pixels.data, image.width(), image.height(), pixels.strides[0],
                        QImage.Format.Format_RGB888)
        return result.copy(), "Face swap active"


def faces_forward(points: np.ndarray, margin: float = 0.18) -> bool:
    # Project the nose onto the line between the outer eye corners to measure yaw.
    across = points[263] - points[33]
    length_squared = float(across @ across)
    if length_squared < 1:
        return False
    nose_position = (points[1] - points[33]) @ across / length_squared
    return margin < nose_position < 1 - margin


def expression_points(aligned: np.ndarray, generated: np.ndarray) -> np.ndarray:
    """Register the generated features while retaining the portrait's proportions."""
    points = aligned.copy()
    for ids in FEATURES:
        points[ids] = generated[ids]
    # Correct the nose position fully, but keep some of its individual shape.
    delta = generated[NOSE] - aligned[NOSE]
    points[NOSE] = aligned[NOSE] + 0.6 * delta + 0.4 * delta.mean(axis=0)
    return points


def _radial_basis(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = (points[:, None, 0] - centers[:, 0]) ** 2
    distances += (points[:, None, 1] - centers[:, 1]) ** 2
    return distances * np.log(distances + 1e-8)


def _sampling_map(
    target: np.ndarray, source: np.ndarray, size: tuple[int, int]
) -> np.ndarray | None:
    """Bound the local expression warp relative to rigid head motion."""
    # Normalize both axes equally, including when a cheek is off screen.
    width, height = size
    scale = max(1, np.linalg.norm(target[152] - target[10]))
    centers = target[ANCHORS] / scale
    # Estimate translation, rotation and one common scale from stable features.
    # Fit only the residual motion with the spline so a bad lip or iris landmark
    # cannot pull the whole face across the image.
    stable = [10, 33, 263, 168, 1, 234, 454, 152]
    live = target[stable] / scale
    reference = source[stable]
    origin = live.mean(axis=0)
    destination = reference.mean(axis=0)
    x, y = (live - origin).T
    u, v = (reference - destination).T
    norm = x @ x + y @ y
    if norm < 1e-6:
        return None
    rotation = np.float32([[x @ u + y @ v, x @ v - y @ u],
                           [y @ u - x @ v, x @ u + y @ v]]) / norm
    unit = np.linalg.norm(rotation[0])
    if not 35 < unit < 180:
        return None
    offsets = source[ANCHORS] - ((centers - origin) @ rotation + destination)
    lengths = np.linalg.norm(offsets, axis=1, keepdims=True) / unit
    if not np.isfinite(lengths).all() or np.median(lengths) > 0.12:
        return None
    offsets *= np.minimum(1.0, 0.095 / np.maximum(lengths, 1e-6))
    count = len(centers)
    system = np.zeros((count + 3, count + 3), np.float32)
    system[:count, :count] = _radial_basis(centers, centers)
    np.fill_diagonal(system[:count, :count], 0.004)
    system[:count, count] = 1
    system[:count, count + 1:] = centers
    system[count:, :count] = system[:count, count:].T
    values = np.zeros((count + 3, 2), np.float32)
    values[:count] = offsets
    success, weights = cv2.solve(system, values)
    if not success:
        return None

    # Evaluate on a coarse grid and upsample the coordinates, not the face texture.
    side = 56
    axis = (np.arange(side, dtype=np.float32) + 0.5) / side
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    grid = (grid * np.float32(size) - 0.5) / scale
    displacement = cv2.gemm(_radial_basis(grid, centers), weights[:count], 1, None, 0)
    displacement += weights[count] + grid @ weights[count + 1:]
    displacement = displacement.reshape(side, side, 2)
    # Bound the two directional derivatives. Their combined norm stays below
    # the rigid scale, preventing folds and near-zero area (stretched pixels).
    dx = np.diff(displacement, axis=1) * (side * scale / width)
    dy = np.diff(displacement, axis=0) * (side * scale / height)
    max_gradient = np.sqrt(np.max(np.sum(dx * dx, axis=2)) + np.max(np.sum(dy * dy, axis=2)))
    if not np.isfinite(max_gradient):
        return None
    displacement *= min(1.0, 0.65 * unit / max(max_gradient, 1e-6))
    # Calculate the rigid part at pixel centers, avoiding repeated edge samples
    # from upsampling the coarse grid directly.
    mapping = cv2.resize(displacement, size, interpolation=cv2.INTER_LINEAR)
    mapping += destination - origin @ rotation
    mapping += np.arange(width, dtype=np.float32)[:, None] * (rotation[0] / scale)
    mapping += np.arange(height, dtype=np.float32)[:, None, None] * (rotation[1] / scale)
    return mapping


def _gaze(points: np.ndarray, eye: list[int], iris: list[int]) -> np.ndarray:
    """Iris position in eye-width units, independent of head roll and zoom."""
    across = points[eye[len(eye) // 2]] - points[eye[0]]
    center = (points[iris[0]] + points[iris[1:]].mean(axis=0)) * 0.5
    offset = center - points[eye].mean(axis=0)
    down = np.float32([-across[1], across[0]])
    return np.float32([offset @ across, offset @ down]) / max(1, across @ across)


def _face_opacity(local: np.ndarray, source: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Feather inside the jaw and preserve live blinks, gaze and speech."""
    width = np.linalg.norm(local[234] - local[454])
    mask = np.zeros(shape, np.uint8)
    upper_edge = local[BROWS] + (local[10] - local[152]) * 0.14
    boundary = np.vstack((upper_edge, local[OUTLINE[3:16]], local[[1, 98, 327]]))
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(boundary).astype(np.int32)), 255)
    # Keep the fade intact even where the jaw touches the crop boundary.
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    fade = np.clip((distance - 1) / max(1, width * FACE_EDGE_FEATHER), 0, 1)
    opacity = fade * fade * (3 - 2 * fade)

    # Retain some actual brow hairs and motion where enhancement tends to
    # create coarse streaks. Use a broader falloff here than on the eyelids.
    brows = np.zeros(shape, np.uint8)
    for arc in BROW_ARCS:
        curve = np.rint(local[arc] * 16).astype(np.int32)
        cv2.polylines(brows, [curve], False, 190, max(2, round(width * 0.068)), shift=4)
    keep_live = cv2.GaussianBlur(brows, (0, 0), max(0.75, width * 0.018)).astype(np.float32) / 255

    # Keep the current pupils and mouth interior sharp between neural updates.
    # Widen the live region during blinks and speech to cover stale edges.
    for index, contour in enumerate([*EYES, INNER_LIPS]):
        live = local[contour]
        predicted = source[contour]
        quarter = len(contour) // 4
        live_gap = np.linalg.norm(live[quarter] - live[3 * quarter])
        predicted_gap = np.linalg.norm(predicted[quarter] - predicted[3 * quarter])
        live_span = np.linalg.norm(live[0] - live[2 * quarter])
        predicted_span = np.linalg.norm(predicted[0] - predicted[2 * quarter])
        opening = live_gap / max(1, live_span)
        change = abs(opening - predicted_gap / max(1, predicted_span))
        if contour is INNER_LIPS:
            strength = min(1.0, max(0.45 + opening * 6, change * 6))
            padding = 0.008
        else:
            iris = IRISES[index]
            gaze = np.linalg.norm(_gaze(local, contour, iris) - _gaze(source, contour, iris))
            strength = min(1.0, max(0.86 + 2 * gaze, (0.22 - opening) * 10, change * 6))
            padding = 0.024
        margin = max(1, round(width * min(0.08, 0.22 * change + padding)))
        # Subpixel coordinates avoid a one-pixel jump as the lips move slowly.
        polygon = np.rint(live * 16).astype(np.int32)
        cv2.fillPoly(keep_live, [polygon], float(strength), shift=4)
        cv2.polylines(keep_live, [polygon], True, float(strength), margin, shift=4)
    keep_live = cv2.GaussianBlur(keep_live, (0, 0), max(0.6, width * 0.008))
    return opacity * np.clip(1 - keep_live, 0, 1)


def _warp(image: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    return cv2.remap(image, mapping, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def _lighting_change(live: np.ndarray, lighting: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    """Track how the light has changed since the network sampled the camera."""
    height, width = opacity.shape
    # Estimate the broad lighting difference on a small grid. Normalize by the
    # blurred mask so hair, background and mouth interiors can't tint the skin.
    size = (32, 32)
    current = cv2.resize(live, size, interpolation=cv2.INTER_AREA)
    weights = cv2.resize(opacity, size, interpolation=cv2.INTER_AREA)
    delta = cv2.subtract(current, lighting, dtype=cv2.CV_32F)
    field = np.dstack((delta * weights[:, :, None], weights))
    radius = max(0.5, size[0] * LIGHTING_RADIUS)
    field = cv2.GaussianBlur(field, (0, 0), radius, sigmaY=radius * width / height)
    offset = field[:, :, :3] / np.maximum(field[:, :, 3:], 1e-5)
    return cv2.resize(offset, (width, height), interpolation=cv2.INTER_CUBIC)


def _fine_detail(live: np.ndarray, warped: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Recover fine texture at display resolution without tinting the skin."""
    width = np.linalg.norm(local[234] - local[454])
    radius = float(np.clip(width * 0.006, 0.8, 2.5))
    # Generate a single brightness correction. Bound contrast so strong
    # highlights and shadows do not acquire bright or dark outlines.
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), radius)
    edges = cv2.subtract(gray, smooth, dtype=cv2.CV_32F)
    sharpen = np.clip(edges, -14, 14) * FACE_SHARPNESS

    # Only carry the high-frequency part of the webcam signal. Allow more
    # detail along the lip line and around the nostrils than on flat skin.
    gray = cv2.cvtColor(live, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), radius)
    texture = cv2.subtract(gray, smooth, dtype=cv2.CV_32F)
    limits = np.full(gray.shape, 8, np.uint8)
    for ids in (NOSE, OUTER_LIPS, *EYES):
        hull = cv2.convexHull(np.rint(local[ids]).astype(np.int32))
        cv2.fillConvexPoly(limits, hull, 20)
    limits = cv2.GaussianBlur(limits, (0, 0), radius * 2).astype(np.float32)
    # Suppress double edges when the live and generated contours disagree.
    texture = np.clip(texture, -limits, limits)
    texture[texture * edges < -8] *= 0.2
    return sharpen + texture * LIVE_TEXTURE


def _render_view(
    region: np.ndarray, local: np.ndarray, prediction: Prediction, pose: Pose
) -> np.ndarray | None:
    distance = pose.distance(prediction.pose)
    if distance >= MAX_POSE_DIFFERENCE:
        return None
    size = (region.shape[1], region.shape[0])
    mapping = _sampling_map(local, prediction.points, size)
    if mapping is None:
        return None
    # Leave sampling headroom for the final warp. Only prefilter when the
    # camera face is much smaller than the enhanced texture.
    texture = prediction.pixels
    edge = max(128, round(np.linalg.norm(local[10] - local[152]) * 2.1))
    if edge < texture.shape[0]:
        texture = cv2.resize(texture, (edge, edge), interpolation=cv2.INTER_AREA)
    ratio = texture.shape[0] / 128
    warped = _warp(texture, (mapping + 0.5) * ratio - 0.5)
    lighting_map = cv2.resize(mapping, (32, 32), interpolation=cv2.INTER_AREA)
    lighting = _warp(prediction.lighting, lighting_map)
    opacity = _face_opacity(local, prediction.points, region.shape[:2])
    # Fade at the edge of the predicted crop and as the view becomes too old
    # for this angle. Never extend a strip of edge pixels across the face.
    border = np.minimum(mapping, 127 - mapping)
    opacity *= np.clip(np.minimum(border[:, :, 0], border[:, :, 1]) / 5, 0, 1)
    opacity *= min(1, (MAX_POSE_DIFFERENCE - distance) / 12)
    correction = _lighting_change(region, lighting, opacity)
    residual = cv2.subtract(warped, region, dtype=cv2.CV_32F) + correction
    residual += _fine_detail(region, warped, local)[:, :, None]
    return opacity[:, :, None] * residual


def blend_face(
    frame: np.ndarray, points: np.ndarray, prediction: Prediction, pose: Pose,
    previous: Prediction | None = None, mix: float = 1.0,
) -> bool:
    height, width = frame.shape[:2]
    x, y, w, h = cv2.boundingRect(points[:468])
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right - left < 16 or bottom - top < 16:
        return False
    region = frame[top:bottom, left:right]
    local = points - np.float32([left, top])
    detail = _render_view(region, local, prediction, pose)
    if detail is None:
        return False
    if previous is not None:
        # Map each view directly onto this frame. Chaining two nonrigid warps
        # can amplify distortion when the head turns during a model refresh.
        earlier = _render_view(region, local, previous, pose)
        if earlier is not None:
            detail = cv2.addWeighted(earlier, 1 - mix, detail, mix, 0)
    result = region + detail
    region[:] = np.clip(np.rint(result), 0, 255)
    return True
