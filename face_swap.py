"""Offline face detection, landmark alignment and portrait blending."""

from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np
from PySide6.QtGui import QImage

from appearance import Appearance
from config import (
    DEFAULT_COVERAGE,
    DETECTION_INTERVAL,
    EDGE_CONTRAST,
    EDGE_TONE_RADIUS,
    FACE_CONFIDENCE,
    FACE_EDGE_FEATHER,
    FACE_SHARPNESS,
    LIGHTING_RADIUS,
    LIVE_DETECTION_SIZE,
    LIVE_SHADING,
    LIVE_TEXTURE,
    MAX_POSE_DIFFERENCE,
    MIN_REFERENCE_FACE_WIDTH,
    MODEL_DIR,
    PHOTO_DETECTION_SIZE,
    POSE_CACHE_SIZE,
    PREDICTION_FADE_MS,
    PROCESSING_THREADS,
    RECOVERY_CONFIDENCE,
    REFERENCE_LIKENESS,
    REPROJECT_LIMIT,
    SWAP_SIZE,
    TRACK_HOLD_SECONDS,
    VIEW_RETENTION_SECONDS,
)
from devices import CPU, Device
from geometry import EYES, INNER_LIPS, reflect, surface_map
from inference import session
from synthesis import Portrait, Prediction, Synthesizer
from tracking import Pose, follow_motion, head_pose, normalize_light, stabilize_mesh, tracking_box


# MediaPipe landmark indices around the outline, brows, eyes, nose and lips.
OUTLINE = [10, 109, 67, 127, 234, 172, 136, 150, 176, 152, 400, 379, 365, 397,
           454, 356, 297, 338]
BROW_ARCS = [[70, 63, 105, 66, 107], [336, 296, 334, 293, 300]]
BROWS = BROW_ARCS[0] + BROW_ARCS[1]
IRISES = [[468, 469, 470, 471, 472], [473, 474, 475, 476, 477]]
NOSE = [168, 6, 195, 4, 1, 2, 98, 97, 326, 327, 64, 294]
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


@dataclass
class TrackedFrame:
    """A snapshot for compositing without touching the active tracker."""

    original: QImage
    pixels: np.ndarray
    points: np.ndarray
    prediction: Prediction
    pose: Pose
    previous: Prediction | None
    mix: float
    depth: np.ndarray
    status: str

    def render(self) -> tuple[QImage, str]:
        if not blend_face(self.pixels, self.points, self.prediction, self.pose,
                          self.previous, self.mix, self.depth):
            return self.original, "Reacquiring face"
        h, w = self.pixels.shape[:2]
        result = QImage(self.pixels.data, w, h, self.pixels.strides[0], QImage.Format.Format_RGB888)
        return result.copy(), self.status


class FaceEngine:
    def __init__(self, device: Device = CPU, size: int = SWAP_SIZE) -> None:
        self.device = device
        self.size = size
        cv2.setNumThreads(PROCESSING_THREADS)
        self.detector = cv2.FaceDetectorYN.create(
            str(MODEL_DIR / "yunet.onnx"), "", (LIVE_DETECTION_SIZE,) * 2, FACE_CONFIDENCE
        )
        # Tracking stays on the CPU to keep it responsive while the graphics
        # adapter is busy generating or enhancing a texture.
        self.mesh = session("face_landmarks_detector.onnx", PROCESSING_THREADS)
        self.input_name = self.mesh.get_inputs()[0].name
        self.synthesizer: Synthesizer | None = None
        self.appearance = Appearance()
        self._portrait: Portrait | None = None
        self._views: list[Prediction] = []
        self._tracked_frames = 0
        self._prediction: Prediction | None = None
        self._transition: Prediction | None = None
        self._updated = 0.0
        self._last_seen = 0.0
        self._last_mesh = None
        self._gray = None
        self._coasting = False
        self._reflected = False
        self._opposite: tuple[Prediction, Prediction] | None = None

    def _detect(self, pixels: np.ndarray, size: int, *, recovery: bool = False) -> list[np.ndarray]:
        height, width = pixels.shape[:2]
        scale = size / max(width, height)
        scaled = cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        square = np.zeros((size, size, 3), np.uint8)
        square[:scaled.shape[0], :scaled.shape[1]] = cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR)
        self.detector.setInputSize((size, size))
        self.detector.setScoreThreshold(RECOVERY_CONFIDENCE if recovery else FACE_CONFIDENCE)
        _, faces = self.detector.detect(square)
        if faces is None:
            return []
        return [face[:14] / scale for face in faces]

    def _mesh(
        self, pixels: np.ndarray, face: np.ndarray, min_presence: float = 0.0,
        *, adjust_light: bool = False, reflected: bool = False,
    ) -> np.ndarray | None:
        x, y, width, height, left_x, left_y, right_x, right_y = face[:8]
        center = (float(x + width / 2), float(y + height / 2))
        angle = np.degrees(np.arctan2(right_y - left_y, right_x - left_x))
        # Fit the complete face and a margin in the model's upright 256 px crop.
        scale = 256 / (1.5 * max(width, height, 1))
        matrix = cv2.getRotationMatrix2D(center, float(angle), scale)
        matrix[:, 2] += 128 - np.array(center)
        crop = cv2.warpAffine(pixels, matrix, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        if adjust_light:
            crop = normalize_light(crop)
        if reflected:
            crop = cv2.flip(crop, 1)
        inputs = {self.input_name: crop[None].astype(np.float32) / 255}
        coordinates, presence = self.mesh.run(["Identity", "Identity_1"], inputs)
        if presence.item() < min_presence or not np.isfinite(coordinates).all():
            return None
        points = coordinates.reshape(-1, 3)
        if reflected:
            points = reflect(points, 256)
        xy = cv2.transform(points[None, :, :2], cv2.invertAffineTransform(matrix))[0]
        return np.column_stack((xy, points[:, 2] / scale))

    def _live_mesh(self, pixels: np.ndarray, moved: np.ndarray | None = None) -> np.ndarray | None:
        previous = self._last_mesh if moved is None else moved
        self._coasting = False
        tracked = None
        motion_pose = head_pose(moved) if moved is not None else None
        if previous is not None:
            box = tracking_box(previous[:, :2])
            for retry, flip in enumerate((self._reflected, not self._reflected)):
                if retry:
                    # A turn can take the nose beyond the old crop. Give
                    # the reflected recovery pass more room on both sides.
                    box[:2] -= 0.12 * box[2:4]
                    box[2:4] *= 1.24
                candidate = self._mesh(pixels, box, 1.0, adjust_light=True, reflected=flip)
                pose = head_pose(candidate) if candidate is not None else None
                if pose is None:
                    continue
                # A plausible-looking mesh can briefly flip the hidden cheek
                # onto the visible one. Verify it against image motion first.
                if motion_pose is None or pose.distance(motion_pose) < 38:
                    tracked = candidate
                    self._reflected = flip
                    break
        if tracked is not None and self._tracked_frames < DETECTION_INTERVAL:
            self._tracked_frames += 1
            return tracked

        self._tracked_frames = 0
        adjusted = normalize_light(pixels)
        enhanced = None
        # A profile can be much easier for the detector from one side.
        # Reflect both the image and the landmark identities on recovery.
        passes = [(False, False), (True, False), (False, True), (True, True)]
        for mirrored, local in passes:
            if local and enhanced is None:
                enhanced = normalize_light(pixels, local=True)
            frame = enhanced if local else adjusted
            if mirrored:
                frame = cv2.flip(frame, 1)
            size = PHOTO_DETECTION_SIZE if local else LIVE_DETECTION_SIZE
            faces = self._detect(frame, size, recovery=local or mirrored)
            anchor = tracked if tracked is not None else moved
            if anchor is None:
                faces.sort(key=lambda f: f[2] * f[3], reverse=True)
            else:
                # Periodic detection should verify the track, not jump to a
                # larger bystander or change the crop on a stationary face.
                nose = anchor[1, :2].copy()
                if mirrored:
                    nose[0] = pixels.shape[1] - 1 - nose[0]
                scale = np.linalg.norm(anchor[10] - anchor[152])
                faces.sort(key=lambda f: np.linalg.norm(f[8:10] - nose))
                faces = [f for f in faces if np.linalg.norm(f[8:10] - nose) < 0.32 * scale]
                if tracked is not None and (not faces or
                        np.linalg.norm(faces[0][8:10] - nose) < 0.10 * scale):
                    return tracked
            for face in faces[:2]:
                mesh = self._mesh(frame, face, 1.0 if local or mirrored else 0.0)
                if mirrored and mesh is not None:
                    mesh = reflect(mesh, pixels.shape[1])
                pose = head_pose(mesh) if mesh is not None else None
                if pose is not None and (motion_pose is None or pose.distance(motion_pose) < 38):
                    self._reflected = mirrored
                    return mesh
            if tracked is not None:
                return tracked
        # Bridge only very short failures with measured movement. A blank
        # frame or scene change must never leave a frozen face on screen.
        if moved is not None and monotonic() - self._last_seen < TRACK_HOLD_SECONDS:
            self._coasting = True
            return moved
        return None

    def prepare(self, image: QImage) -> Portrait:
        pixels = rgb_pixels(image)
        adjusted = normalize_light(pixels)
        faces = self._detect(adjusted, PHOTO_DETECTION_SIZE)
        if not faces:
            raise ValueError("No face found. Choose a well-lit, front-facing portrait.")
        if len(faces) > 1:
            raise ValueError("Several faces found. Crop the photo to one person.")
        face = faces[0]
        if face[2] < MIN_REFERENCE_FACE_WIDTH:
            raise ValueError("Face too small. Choose a closer portrait or crop around the face.")
        mesh = self._mesh(adjusted, face, adjust_light=True)
        if mesh is None or not faces_forward(mesh[:, :2]):
            raise ValueError("Choose a straight-on photo with both eyes and the mouth visible.")
        points = mesh[:, :2]
        outline = points[OUTLINE]
        if np.any(outline < 0) or np.any(outline >= [image.width(), image.height()]):
            raise ValueError("Face cut off. Include the whole forehead and chin.")
        portrait = self.load_synthesizer().encode(adjusted, points)
        portrait.parts = self.appearance.prepare(pixels, points)
        return portrait

    def load_synthesizer(self) -> Synthesizer:
        if self.synthesizer is None:
            self.synthesizer = Synthesizer(self.device, self.size)
        return self.synthesizer

    def reset(self) -> None:
        self.appearance.reset()
        self._portrait = None
        self._gray = self._last_mesh = None
        self._coasting = False
        self._reflected = False
        self._opposite = None
        self._views.clear()
        self._tracked_frames = 0
        self._prediction = None
        self._transition = None
        if self.synthesizer is not None:
            self.synthesizer.reset()

    def close(self) -> None:
        self.appearance.close()
        if self.synthesizer is not None:
            self.synthesizer.close()

    def _track(self, mesh: np.ndarray, moved: np.ndarray | None = None) -> np.ndarray:
        previous = self._last_mesh if moved is None else moved
        if previous is not None:
            old_size = np.linalg.norm(previous[10] - previous[152])
            size = np.linalg.norm(mesh[10] - mesh[152])
            shift = np.linalg.norm(mesh[:468, :2].mean(axis=0) - previous[:468, :2].mean(axis=0))
            if shift > 0.30 * (size + old_size) or not 0.6 * old_size < size < 1.65 * old_size:
                self.reset()
            else:
                stable = stabilize_mesh(mesh, previous, FEATURES)
                if head_pose(stable) is not None:
                    mesh = stable
        self._last_seen = monotonic()
        self._last_mesh = mesh
        return mesh

    def _accept_prediction(self, fresh: Prediction) -> None:
        # When the head crosses the frame edge, keep a more complete view at
        # this angle. Tracking still moves that view with the current face.
        coverage = fresh.face_coverage()
        if coverage < 0.98 and any(
            view.pose.distance(fresh.pose) <= 8 and view.face_coverage() > coverage + 0.02
            for view in self._views
        ):
            return
        # Locate the synthesized features themselves. Their positions can
        # differ from the webcam's, even in the same aligned crop.
        # Sample the enhanced texture directly. Transform pixel centers back
        # to the same native coordinate system as the lighting and warp.
        ratio = fresh.pixels.shape[0] / fresh.size
        box = tracking_box((fresh.points + 0.5) * ratio - 0.5)
        generated = self._mesh(fresh.pixels, box)
        if generated is not None and abs(fresh.pose.yaw) < 60 and abs(fresh.pose.pitch) < 48:
            features = (generated[:, :2] + 0.5) / ratio - 0.5
            # A failed landmark fit on an enhanced texture must not drag
            # the eye or mouth to the wrong location for a whole prediction.
            errors = np.linalg.norm(features[ANCHORS] - fresh.points[ANCHORS], axis=1) * (128 / fresh.size)
            if np.median(errors) < 7 and errors.max() < 18:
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
        if distance > MAX_POSE_DIFFERENCE and abs(pose.yaw) > 25:
            # A rapid left-to-right turn may happen before a second real
            # view is ready. Prefer real views whenever they are close.
            other = Pose(-pose.yaw, pose.pitch)
            source = min(self._views, key=lambda view: view.pose.distance(other))
            if source.pose.distance(other) + 12 < distance:
                if self._opposite is None or self._opposite[0] is not source:
                    self._opposite = source, Prediction(
                        cv2.flip(source.pixels, 1), reflect(source.points, source.size),
                        cv2.flip(source.lighting, 1), Pose(-source.pose.yaw, source.pose.pitch),
                        None if source.support is None else cv2.flip(source.support, 1),
                        None if source.mask is None else cv2.flip(source.mask, 1),
                    )
                best = self._opposite[1]
                distance = best.pose.distance(pose)
        if distance >= REPROJECT_LIMIT:
            self._prediction = self._transition = None
            return None
        current = self._prediction
        if current is not None and any(view is current for view in self._views):
            # Hysteresis prevents flickering at the midpoint between two views.
            if current.pose.distance(pose) < min(distance + 4, REPROJECT_LIMIT):
                return current
        if best is not current:
            # Do not dissolve a previous profile across the opposite
            # cheek. Only blend views that can still follow this pose.
            self._transition = (current if current is not None and
                                current.pose.distance(pose) < MAX_POSE_DIFFERENCE else None)
            self._updated = monotonic()
            self._prediction = best
        return best

    def apply(self, image: QImage, portrait: Portrait,
              coverage: str = DEFAULT_COVERAGE) -> tuple[QImage, str]:
        frame = self.track_frame(image, portrait, coverage)
        return frame.render() if isinstance(frame, TrackedFrame) else frame

    def track_frame(self, image: QImage, portrait: Portrait,
                    coverage: str) -> TrackedFrame | tuple[QImage, str]:
        pixels = rgb_pixels(image)
        if self._portrait is not portrait or monotonic() - self._last_seen > VIEW_RETENTION_SECONDS:
            self.reset()
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        moved = None
        if self._last_mesh is not None and monotonic() - self._last_seen < TRACK_HOLD_SECONDS:
            moved = follow_motion(self._gray, gray, self._last_mesh)
        mesh = self._live_mesh(pixels, moved)
        if mesh is not None and moved is not None and not self._coasting:
            # A single bad detection can be a valid-looking mesh on another
            # face. Bridge that frame only while optical flow is trustworthy.
            displacement = np.linalg.norm(mesh[:468, :2] - moved[:468, :2], axis=1)
            if np.median(displacement) > 0.20 * np.linalg.norm(moved[10] - moved[152]):
                if monotonic() - self._last_seen < TRACK_HOLD_SECONDS:
                    mesh = moved
                    self._coasting = True
        if mesh is None:
            sample = cv2.cvtColor(cv2.resize(pixels, (32, 32)), cv2.COLOR_RGB2GRAY)
            if sample.max() < 18:
                return image, "More light needed"
            if sample.min() > 238:
                return image, "Reduce glare"
            return image, "Looking for a face"
        if not self._coasting:
            mesh = self._track(mesh, moved)
            self._gray = gray
        pose = head_pose(mesh)
        if pose is None:
            return image, "Reacquiring face"
        points = mesh[:, :2].copy()
        if not self._coasting:
            self._portrait = portrait
            fresh = self.load_synthesizer().update(pixels, points, portrait, pose)
            if fresh is not None:
                self._accept_prediction(fresh)
        self.appearance.apply(pixels, points, pose, portrait.parts, coverage)
        prediction = self._select_view(pose)
        if prediction is None:
            return image, "Matching angle…" if self._views else "Preparing face…"
        elapsed_ms = (monotonic() - self._updated) * 1000
        if elapsed_ms >= PREDICTION_FADE_MS or (self._transition is not None and
                self._transition.pose.distance(pose) >= MAX_POSE_DIFFERENCE):
            self._transition = None
        mix = min(1.0, elapsed_ms / max(1, PREDICTION_FADE_MS))
        status = "Face swap active"
        if coverage != "Face" and (not self.appearance.enabled or portrait.parts is None):
            status = "Face only"
        return TrackedFrame(image, pixels, points, prediction, pose, self._transition,
                            mix, mesh[:, 2], status)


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
    # Anchoring every synthesized landmark exactly to its webcam counterpart
    # erases the portrait's proportions. Carry the expression relative to
    # the original head pose, with closer registration inside the mouth.
    likeness = float(np.clip(REFERENCE_LIKENESS, 0, 1))
    for ids in [*EYES, OUTER_LIPS]:
        points[ids] += (1 - 0.88 * likeness) * (generated[ids] - aligned[ids])
    points[INNER_LIPS] += (1 - 0.33 * likeness) * (generated[INNER_LIPS] - aligned[INNER_LIPS])
    for iris in IRISES:
        points[iris] = generated[iris]
    delta = generated[NOSE] - aligned[NOSE]
    points[NOSE] += (1 - 0.90 * likeness) * delta + 0.90 * likeness * delta.mean(axis=0)
    return points


def _radial_basis(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = (points[:, None, 0] - centers[:, 0]) ** 2
    distances += (points[:, None, 1] - centers[:, 1]) ** 2
    return distances * np.log(distances + 1e-8)


def _sampling_map(
    target: np.ndarray, source: np.ndarray, size: tuple[int, int], source_size: int = 128,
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
    if not 0.27 < unit / source_size < 1.41:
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
    # Each grid column shares its horizontal distances and each row shares
    # its vertical distances. Evaluate those only once per row or column.
    dx2 = (grid[:side, 0, None] - centers[:, 0]) ** 2
    dy2 = (grid[::side, 1, None] - centers[:, 1]) ** 2
    basis = (dy2[:, None, :] + dx2[None, :, :]).reshape(-1, count)
    basis *= cv2.log(basis + 1e-8)
    displacement = cv2.gemm(basis, weights[:count], 1, None, 0)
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


def _smoothstep(value: np.ndarray) -> np.ndarray:
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _opening(contour: np.ndarray) -> float:
    """Measure three lid or lip gaps normal to the line between corners."""
    q = len(contour) // 4
    across = contour[2 * q] - contour[0]
    normal = np.float32([-across[1], across[0]])
    upper = contour[q - 1:q + 2]
    lower = contour[3 * q + 1:3 * q - 2:-1]
    gaps = np.abs((lower - upper) @ normal)
    # One noisy landmark should not open or close the entire mouth.
    return float(np.partition(gaps, 1)[1] / max(1, across @ across))


def _face_width(points: np.ndarray) -> float:
    # The cheek span can collapse in profile. Keep the blend, expression
    # masks and skin filter on the same scale while the head turns.
    return float(max(np.linalg.norm(points[234] - points[454]),
                     0.63 * np.linalg.norm(points[10] - points[152])))


def _face_masks(
    local: np.ndarray, source: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return swap opacity and a separate mask for the portrait's interior."""
    width = _face_width(local)
    mask = np.zeros(shape, np.uint8)
    upper_edge = local[BROWS] + (local[10] - local[152]) * 0.14
    boundary = np.vstack((upper_edge, local[OUTLINE], local[[1, 98, 327]]))
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(boundary * 16).astype(np.int32)), 255, shift=4)
    # Keep the fade intact even where the jaw touches the crop boundary.
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    fade = (distance - 1) / max(1, width * FACE_EDGE_FEATHER)
    opacity = _smoothstep(fade)
    # Continue matching the skin just inside the feather. Keep this separate
    # from the eye and lip cutouts so a blink cannot change the skin tone.
    interior = _smoothstep((fade - 0.25) / 1.6)

    # Retain some actual brow hairs and motion where enhancement tends to
    # create coarse streaks. Use a broader falloff here than on the eyelids.
    brows = np.zeros(shape, np.uint8)
    for arc in BROW_ARCS:
        curve = np.rint(local[arc] * 16).astype(np.int32)
        cv2.polylines(brows, [curve], False, 42, max(2, round(width * 0.068)), shift=4)
    keep_live = cv2.GaussianBlur(brows, (0, 0), max(0.75, width * 0.018)).astype(np.float32) / 255

    # Keep the current pupils and mouth interior sharp between neural updates.
    # Widen the live region during blinks and speech to cover stale edges.
    for index, contour in enumerate([*EYES, INNER_LIPS]):
        live = local[contour]
        predicted = source[contour]
        opening = _opening(live)
        change = abs(opening - _opening(predicted))
        if contour is INNER_LIPS:
            strength = min(1.0, max(0.55 + opening * 7, change * 8))
            padding = 0.010
            # Move the live lip line with speech so stale teeth don't show
            # when the camera mouth has already closed.
            if change > 0.025:
                outer = np.rint(local[OUTER_LIPS] * 16).astype(np.int32)
                cv2.fillPoly(keep_live, [outer], min(0.65, 3 * (change - 0.025)), shift=4)
        else:
            iris = IRISES[index]
            gaze = np.linalg.norm(_gaze(local, contour, iris) - _gaze(source, contour, iris))
            strength = min(1.0, max(0.32 + 9 * gaze, (0.24 - opening) * 10, change * 8))
            padding = 0.014
        margin = max(1, round(width * min(0.08, 0.22 * change + padding)))
        # Subpixel coordinates avoid a one-pixel jump as the lips move slowly.
        polygon = np.rint(live * 16).astype(np.int32)
        cv2.fillPoly(keep_live, [polygon], float(strength), shift=4)
        cv2.polylines(keep_live, [polygon], True, float(strength), margin, shift=4)
    keep_live = cv2.GaussianBlur(keep_live, (0, 0), max(0.6, width * 0.008))
    return opacity * np.clip(1 - keep_live, 0, 1), interior


def _warp(image: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    return cv2.remap(image, mapping, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _mean_offset(weighted: np.ndarray, weights: np.ndarray, radius: float,
                 size: tuple[int, int]) -> np.ndarray:
    """Smooth only valid samples, with the same radius on both camera axes."""
    width, height = size
    field = cv2.GaussianBlur(
        np.dstack((weighted, weights)), (0, 0), max(0.5, radius * weights.shape[1] / width),
        sigmaY=max(0.5, radius * weights.shape[0] / height), borderType=cv2.BORDER_CONSTANT,
    )
    return field[:, :, :-1] / np.maximum(field[:, :, -1:], 1e-5)


def _lighting_change(
    live: np.ndarray, lighting: np.ndarray, residual: np.ndarray, opacity: np.ndarray,
    interior: np.ndarray, face_width: float,
) -> np.ndarray:
    """Track camera exposure in the center and match nearby skin around the rim."""
    size = (live.shape[1], live.shape[0])
    current = cv2.resize(live, (32, 32), interpolation=cv2.INTER_AREA)
    weights = cv2.resize(opacity, (32, 32), interpolation=cv2.INTER_AREA)
    delta = cv2.subtract(current, lighting, dtype=cv2.CV_32F)
    weighted = delta * weights[:, :, None]
    broad = _mean_offset(weighted, weights, face_width * LIGHTING_RADIUS, size)
    if LIVE_SHADING > 0:
        # Exposure can change independently on each cheek. Follow those
        # changes at a finer scale in luminance only. Work on the small
        # grid and bound the difference to avoid copying moving features.
        luma = cv2.cvtColor(weighted, cv2.COLOR_RGB2GRAY)
        shade = _mean_offset(luma, weights, face_width * 0.08, size)[:, :, 0]
        baseline = cv2.cvtColor(broad, cv2.COLOR_RGB2GRAY)
        change = np.clip(shade - baseline, -18, 18) * min(LIVE_SHADING, 1.0)
        broad += change[:, :, None]

    # Weight before shrinking. Otherwise a single pixel of background, hair
    # or crop padding can change the color of a whole block of cheek pixels.
    weights = cv2.resize(opacity, (48, 48), interpolation=cv2.INTER_AREA)
    masked = cv2.multiply(residual, cv2.merge((opacity, opacity, opacity)))
    weighted = cv2.resize(masked, (48, 48), interpolation=cv2.INTER_AREA)
    local = _mean_offset(weighted, weights, face_width * EDGE_TONE_RADIUS, size)
    return cv2.blendLinear(cv2.resize(broad, size), cv2.resize(-local, size), interior, 1 - interior)


def _fine_detail(live: np.ndarray, warped: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Recover fine texture at display resolution without tinting the skin."""
    width = _face_width(local)
    radius = float(np.clip(width * 0.006, 0.8, 2.5))
    # Generate a single brightness correction. Bound contrast so strong
    # highlights and shadows do not acquire bright or dark outlines.
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), radius)
    edges = cv2.subtract(gray, smooth, dtype=cv2.CV_32F)

    # Only carry the high-frequency part of the webcam signal. Allow more
    # detail along the lip line and around the nostrils than on flat skin.
    gray = cv2.cvtColor(live, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), radius)
    texture = cv2.subtract(gray, smooth, dtype=cv2.CV_32F)
    limits = np.full(gray.shape, 10, np.uint8)
    for ids in (NOSE, OUTER_LIPS, *EYES):
        hull = cv2.convexHull(np.rint(local[ids]).astype(np.int32))
        cv2.fillConvexPoly(limits, hull, 20)
    limits = cv2.GaussianBlur(limits, (0, 0), radius * 2).astype(np.float32)
    # Real fine detail in the camera frame helps distinguish strands of
    # hair and skin texture from the upscaler's repeating patterns. Sharpen
    # supported edges and soften isolated synthetic spikes on flat skin.
    contrast = cv2.blur(np.abs(texture), (5, 5))
    support = np.clip(contrast / 5, 0, 1)
    support = np.maximum(support, (limits - 10) / 10)
    # Avoid outlining high-contrast lashes and lip edges a second time.
    sharpen = np.clip(edges, -9, 9) * support * FACE_SHARPNESS
    sharpen -= np.clip(edges, -18, 18) * (1 - support) * 0.5
    # Recover the slightly wider strands and creases lost in the small
    # model crop. Limit this band to skin, away from moving feature edges.
    wider = cv2.GaussianBlur(smooth, (0, 0), radius * 1.7)
    band = cv2.subtract(smooth, wider, dtype=cv2.CV_32F)
    texture += np.clip(band, -6, 6) * ((20 - limits) * 0.08)
    # Suppress double edges on misaligned contours.
    texture *= np.clip(1 - np.abs(edges) * 0.035, 0.12, 1)
    texture[texture * edges < -8] *= 0.2
    return sharpen + np.clip(texture, -limits, limits) * LIVE_TEXTURE


def _rim_weight(residual: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """Reject narrow dark or bright contours that survive local color matching."""
    # A mean offset corrects a color cast but cannot remove an isolated
    # strand of hair. Roll off excess contrast while retaining RGB ratios.
    luma = cv2.cvtColor(residual, cv2.COLOR_RGB2GRAY)
    square = interior * interior
    fourth = square * square
    limit = max(1, EDGE_CONTRAST) + 14 * square + 240 * fourth * fourth
    ratio = luma / limit
    return 1 - (1 - interior * fourth) * (1 - 1 / cv2.sqrt(1 + ratio * ratio))


def _render_view(
    region: np.ndarray, local: np.ndarray, prediction: Prediction, pose: Pose,
    depth: np.ndarray | None = None,
) -> np.ndarray | None:
    distance = pose.distance(prediction.pose)
    if distance >= REPROJECT_LIMIT:
        return None
    size = (region.shape[1], region.shape[0])
    # As the angle changes, switch from small expression corrections to a
    # projection of the visible surface. Blend the coordinates only where
    # both maps have valid samples.
    # Even when the two views have similar angles, a full profile can
    # contain overlapping landmarks around the far eye and nose.
    amount = max((distance - MAX_POSE_DIFFERENCE + 16) / 16,
                 (abs(pose.yaw) - 42) / 20)
    amount = float(_smoothstep(amount))
    mapping = _sampling_map(local, prediction.points, size, prediction.size) if amount < 1 else None
    visibility = None
    if amount > 0 or mapping is None:
        surface = surface_map(local, prediction.points, size, depth)
        if surface is None:
            if mapping is None:
                return None
        else:
            projection, visibility = surface
            if mapping is None:
                mapping = projection
            else:
                # Do not stretch the last column of a visible triangle
                # into a hole. Fade that area back to the current frame.
                weight = np.minimum(1, visibility * 3) * amount
                mapping += (projection - mapping) * weight[:, :, None]
                visibility = 1 - min(1, 2 * amount) * (1 - visibility)
    if mapping is None:
        return None
    # Leave sampling headroom for the final warp. Only prefilter when the
    # camera face is much smaller than the enhanced texture.
    texture = prediction.texture(round(np.linalg.norm(local[10] - local[152]) * 2.1))
    ratio = texture.shape[0] / prediction.size
    warped = _warp(texture, mapping if ratio == 1 else (mapping + 0.5) * ratio - 0.5)
    lighting_map = cv2.resize(mapping, (32, 32), interpolation=cv2.INTER_AREA)
    lighting = _warp(prediction.lighting, lighting_map)
    opacity, interior = _face_masks(local, prediction.points, region.shape[:2])
    # Fade at the edge of the predicted crop and as the view becomes too old
    # for this angle. Never extend a strip of edge pixels across the face.
    border = np.minimum(mapping, prediction.size - 1 - mapping)
    valid = _smoothstep((np.minimum(border[:, :, 0], border[:, :, 1]) - 1) / (prediction.size * 0.047))
    if prediction.support is not None:
        valid *= cv2.remap(prediction.support, mapping, None, cv2.INTER_LINEAR)
    if prediction.mask is not None:
        valid *= cv2.remap(prediction.mask, mapping, None, cv2.INTER_LINEAR)
    if visibility is not None:
        valid *= visibility
    opacity *= valid
    interior *= valid
    residual = cv2.subtract(warped, region, dtype=cv2.CV_32F)
    face_width = _face_width(local)
    residual += _lighting_change(region, lighting, residual, opacity, interior, face_width)
    detail = _fine_detail(region, warped, local) * interior
    cv2.add(residual, cv2.merge((detail, detail, detail)), dst=residual)
    opacity *= _rim_weight(residual, interior)
    opacity *= float(_smoothstep((REPROJECT_LIMIT - distance) / 25))
    return cv2.multiply(residual, cv2.merge((opacity, opacity, opacity)))


def blend_face(
    frame: np.ndarray, points: np.ndarray, prediction: Prediction, pose: Pose,
    previous: Prediction | None = None, mix: float = 1.0,
    depth: np.ndarray | None = None,
) -> bool:
    height, width = frame.shape[:2]
    x, y, w, h = cv2.boundingRect(points[:468])
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right - left < 16 or bottom - top < 16:
        return False
    region = frame[top:bottom, left:right]
    local = points - np.float32([left, top])
    detail = _render_view(region, local, prediction, pose, depth)
    if detail is None:
        return False
    if previous is not None:
        # Map each view directly onto this frame. Chaining two nonrigid warps
        # can amplify distortion when the head turns during a model refresh.
        earlier = _render_view(region, local, previous, pose, depth)
        if earlier is not None:
            detail = cv2.addWeighted(earlier, 1 - mix, detail, mix, 0)
    # Round and saturate in one step inside the camera's face region.
    cv2.add(region, detail, dst=region, dtype=cv2.CV_8U)
    return True
