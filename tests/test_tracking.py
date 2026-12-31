"""Angle, lighting and coverage regressions without a camera or ONNX weights."""

import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from appearance import ANCHORS, Parts, _parts, transfer
from config import DETECTION_INTERVAL, MODEL_DIR
from face_swap import EYES, FEATURES, INNER_LIPS, IRISES, FaceEngine
from geometry import reflect, surface_map
from tracking import (
    FLOW_ANCHORS, Pose, _turn_from_flow, follow_motion, head_pose,
    normalize_light, stabilize_mesh, tracking_box,
)


def face():
    lines = (MODEL_DIR / "canonical_face_model.obj").read_text(encoding="ascii").splitlines()
    vertices = np.float32([line.split()[1:] for line in lines if line.startswith("v ")])
    # Convert the canonical coordinates to camera pixels and add both irises.
    points = np.vstack([vertices, np.repeat(vertices[[33, 263]], 5, axis=0)])
    return points * np.float32([11, -11, -11]) + np.float32([128, 128, 0])


def turned(yaw):
    origin = np.float32([128, 128, 0])
    rotation = cv2.Rodrigues(np.deg2rad(np.float32([0, yaw, 0])))[0]
    return (face() - origin) @ rotation.T + origin


class TrackingTests(unittest.TestCase):
    def test_profile_yaw_survives_flattened_depth_but_invalid_eye_span_does_not(self):
        for angle in (-70, -62, 55, 68):
            profile = turned(angle)
            profile[:, 2] *= 0.48
            pose = head_pose(profile)
            self.assertIsNotNone(pose)
            self.assertAlmostEqual(pose.yaw, -angle, delta=2)
        collapsed = face()
        collapsed[[33, 263], 0] = [103, 153]
        self.assertIsNone(head_pose(collapsed))

    def test_fast_turn_motion_bridge_moves_the_nose_and_cheeks_independently(self):
        previous = np.zeros((256, 256), np.uint8)
        current = previous.copy()
        ok = np.ones((len(FLOW_ANCHORS), 1), np.uint8)
        errors = np.zeros_like(ok, dtype=np.float32)
        for yaw in [-70, -50, -30, 0, 30, 50, 70]:
            with self.subTest(yaw=yaw):
                start = turned(yaw)
                end = turned(yaw + (-22 if yaw > 0 else 22))
                delta = (end - start)[FLOW_ANCHORS, :2]

                def measured(old, new, points, *args, **kwargs):
                    # Simulate perfect forward and backward LK measurements.
                    sign = 1 if np.shares_memory(old, previous) else -1
                    return points + sign * delta, ok, errors

                with patch("cv2.calcOpticalFlowPyrLK", side_effect=measured):
                    result = follow_motion(previous, current, start)
                self.assertIsNotNone(result)
                np.testing.assert_allclose(result[:, :2], end[:, :2], atol=0.01)
                self.assertLess(head_pose(result).distance(head_pose(end)), 0.1)

    def test_turn_fit_rejects_unreliable_depth_or_nonrigid_stretch(self):
        mesh = face()
        flat = mesh.copy()
        flat[:, 2] = 0
        target = turned(25)[FLOW_ANCHORS, :2]
        self.assertIsNone(_turn_from_flow(flat, FLOW_ANCHORS, target))
        self.assertIsNone(_turn_from_flow(mesh, FLOW_ANCHORS, target * [1.9, 1]))
        self.assertIsNone(_turn_from_flow(mesh, FLOW_ANCHORS[:5], target[:5]))

    def test_reflected_retry_corrects_a_one_frame_profile_reversal(self):
        initial = turned(48)
        engine = Mock(_last_mesh=initial, _reflected=False, _tracked_frames=0)
        engine._mesh.side_effect = [turned(-51), turned(59)]
        result = FaceEngine._live_mesh(engine, np.zeros((320, 320, 3), np.uint8), turned(57))
        self.assertTrue(engine._reflected)
        self.assertEqual(engine._mesh.call_count, 2)
        np.testing.assert_allclose(result, turned(59))

    def test_subpixel_tracking_box_moves_continuously(self):
        coords = face()[:, :2]
        a = tracking_box(coords)
        b = tracking_box(coords + np.float32([0.25, -0.3]))
        np.testing.assert_allclose(b - a, [0.25, -0.3, 0, 0, 0.25, -0.3, 0.25, -0.3], atol=3e-5)

    def test_stabilization_follows_motion_but_reduces_jitter_and_spikes(self):
        moved = face() + np.float32([19, -7, 0])
        detected = moved + np.random.default_rng(4).normal(0, 0.25, moved.shape).astype(np.float32)
        detected[1, 0] += 55
        result = stabilize_mesh(detected, moved, FEATURES)
        self.assertLess(np.abs(result - moved).max(), 0.5)
        self.assertLess((result - moved).std(), 0.10)
        self.assertIsNotNone(head_pose(result))

    def test_blinks_and_speech_are_not_held_back_by_stabilization(self):
        initial = face()
        current = initial.copy()
        lid = EYES[0][1:8]
        lower_lip = INNER_LIPS[11:]
        current[lid, 1] += 5
        current[lower_lip, 1] += 8
        result = stabilize_mesh(current, initial, FEATURES)
        np.testing.assert_allclose(result[lid], current[lid], atol=0.1)
        np.testing.assert_allclose(result[lower_lip], current[lower_lip], atol=0.1)

    def test_subtle_glance_and_lower_lip_move_before_the_rest_of_the_face(self):
        initial = face()
        current = initial.copy()
        iris = IRISES[1]
        lower = INNER_LIPS[11:]
        current[iris, 0] += 1.2
        current[lower, 1] += 1.7
        current[100, 1] += 1.7
        result = stabilize_mesh(current, initial, FEATURES)
        self.assertGreater((result[iris, 0] - initial[iris, 0]).mean(), 1.0)
        self.assertGreater((result[lower, 1] - initial[lower, 1]).mean(), 1.4)
        self.assertLess(result[100, 1] - initial[100, 1], 0.8)
        np.testing.assert_array_equal(result[IRISES[0]], initial[IRISES[0]])

    def test_periodic_detection_keeps_the_current_face_with_a_larger_bystander(self):
        mesh = face()
        engine = Mock(_last_mesh=mesh, _reflected=False, _tracked_frames=DETECTION_INTERVAL)
        engine._mesh.return_value = mesh.copy()
        nearby = np.zeros(14, np.float32)
        nearby[2:4] = 150
        nearby[8:10] = mesh[1, :2]
        distant = nearby.copy()
        distant[2:4] = 250
        distant[8] += 280
        engine._detect.return_value = [distant, nearby]
        result = FaceEngine._live_mesh(engine, np.full((480, 640, 3), 128, np.uint8))
        engine._mesh.assert_called_once()
        np.testing.assert_array_equal(result, mesh)

    def test_mirror_preserves_left_right_and_depth(self):
        mesh = face()
        flipped = reflect(mesh, 256)
        self.assertEqual(flipped[33, 2], mesh[263, 2])
        self.assertAlmostEqual(flipped[61, 0], 255 - mesh[291, 0], places=4)
        np.testing.assert_allclose(reflect(flipped, 256), mesh, atol=2e-5)

    def test_profiles_and_nods_keep_visible_surface(self):
        mesh = face()
        origin = np.float32([128, 128, 0])
        for yaw, pitch in [(77, 0), (-77, 0), (0, 51), (0, -55), (35, 30)]:
            with self.subTest(yaw=yaw, pitch=pitch):
                rotation = cv2.Rodrigues(np.deg2rad(np.float32([pitch, yaw, 0])))[0]
                moved = (mesh - origin) @ rotation.T + origin
                self.assertIsNotNone(head_pose(moved))
                result = surface_map(moved[:, :2], mesh[:, :2] / 2, (256, 256), moved[:, 2])
                self.assertIsNotNone(result)
                coords, visible = result
                self.assertTrue(np.isfinite(coords).all())
                self.assertGreater(visible.mean(), 0.08)
                self.assertEqual(visible[0, 0], 0)
        self.assertIsNone(head_pose(np.zeros_like(mesh)))
        self.assertIsNone(surface_map(np.zeros((478, 2)), mesh[:, :2], (64, 64), None))

    @patch("tracking.AUTO_LIGHTING", True)
    def test_exposure_recovery_does_not_modify_the_input(self):
        for base in (3, 219):
            rgb = np.repeat((np.indices((64, 64))[0] // 3 + base)[:, :, None], 3, axis=2)
            rgb = rgb.astype(np.uint8)
            copy = rgb.copy()
            self.assertGreater(np.ptp(normalize_light(rgb)), np.ptp(rgb))
            np.testing.assert_array_equal(rgb, copy)
        black = np.zeros((40, 40, 3), np.uint8)
        self.assertFalse(normalize_light(black).any())

    def test_motion_bridge_follows_translation_and_rejects_a_blank_frame(self):
        old = np.random.default_rng(12).integers(0, 255, (256, 256), dtype=np.uint8)
        new = cv2.warpAffine(old, np.float32([[1, 0, 4], [0, 1, 2]]), (256, 256))
        mesh = face()
        moved = follow_motion(old, new, mesh)
        self.assertIsNotNone(moved)
        np.testing.assert_allclose(moved[1, :2] - mesh[1, :2], [4, 2], atol=0.5)
        self.assertIsNone(follow_motion(old, np.zeros_like(old), mesh))

    def test_skin_color_fades_inside_subject_and_camera_bounds(self):
        rgb = np.full((256, 256, 3), 100, np.uint8)
        anchors = face()[ANCHORS, :2]
        logits = np.zeros((256, 256, 6), np.float32)
        logits[:, :180, 3] = 10
        parts = _parts(rgb, anchors, logits)
        skin = parts.masks[:, :, 2]
        self.assertFalse(skin[:, 180:].any())
        self.assertFalse(skin[:, 0].any())
        self.assertGreater(skin[128, 120], 0.99)
        self.assertTrue((np.diff(skin[128, :5]) >= 0).all())
        self.assertTrue((np.diff(skin[128, 174:181]) <= 0).all())

    @patch("appearance.COLOR_TRANSFER", 0.7)
    def test_only_person_mode_changes_clothing_and_both_protect_background(self):
        rgb = np.full((256, 256, 3), 100, np.uint8)
        points = face()[:, :2]
        masks = np.zeros((256, 256, 4), np.float32)
        masks[60:130, 90:160, 2] = 1
        masks[210:, 50:200, 3] = 1
        live = Parts(points[ANCHORS], masks, {3: np.full(3, 100), 4: np.full(3, 100)}, rgb)
        ref = Parts(points[ANCHORS], masks, {3: np.full(3, 130), 4: np.full(3, 25)}, rgb)
        for mode in ("Head", "Person"):
            output = rgb.copy()
            transfer(output, points, Pose(0, 0), ref, live, mode)
            self.assertGreater(output[100, 120, 0], 100)
            self.assertEqual(output[0, 0, 0], 100)
            self.assertEqual(output[240, 120, 0] < 100, mode == "Person")
