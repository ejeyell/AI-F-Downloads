"""Regression checks for live expressions, with no webcam or model files."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from face_swap import (
    BROWS, EYES, INNER_LIPS, IRISES, NOSE, OUTER_LIPS, OUTLINE, FaceEngine,
    _face_masks, _fine_detail, _gaze, _opening, _sampling_map, blend_face, expression_points,
)
from synthesis import Prediction, _match_chroma, _sample_crop, aligned_face
from tracking import Pose


def landmarks() -> np.ndarray:
    """Synthetic 200 px face with open eyes and a closed mouth."""
    points = np.full((478, 2), 100, np.float32)

    def ellipse(ids, x, y, rx, ry):
        angles = np.arange(len(ids)) * (2 * np.pi / len(ids))
        points[ids] = np.column_stack((x - rx * np.cos(angles), y - ry * np.sin(angles)))

    ellipse(OUTLINE, 100, 100, 90, 76)
    points[OUTLINE] = points[OUTLINE, ::-1]
    points[BROWS, 0] = np.linspace(40, 160, len(BROWS))
    points[BROWS, 1] = 54
    for x, eye, iris in zip([66, 134], EYES, IRISES):
        ellipse(eye, x, 76, 20, 6)
        points[iris] = [x, 76]
    ellipse(INNER_LIPS, 100, 136, 26, 1)
    ellipse(OUTER_LIPS, 100, 136, 30, 7)
    points[NOSE] = [[100, 68], [100, 80], [100, 91], [100, 100], [100, 105],
                    [100, 113], [86, 110], [93, 110], [107, 110], [114, 110],
                    [84, 106], [116, 106]]
    return points


class FaceDetailTests(unittest.TestCase):
    def test_native_512_warp_samples_both_halves_and_respects_visibility(self):
        live = np.full((200, 200, 3), 120, np.uint8)
        points = landmarks()
        pose = Pose(0, 0)
        lighting, aligned, support = aligned_face(live, points, 512, pose)
        pixels = np.full_like(lighting, 75)
        pixels[:, 256:] = 170
        prediction = Prediction(pixels, aligned, lighting, pose, support)
        result = live.copy()
        self.assertTrue(blend_face(result, points, prediction, pose))
        self.assertLess(result[100, 75, 0], 95)
        self.assertGreater(result[100, 125, 0], 150)
        prediction.mask = np.ones((512, 512), np.float32)
        prediction.mask[:, 256:] = 0
        result = live.copy()
        self.assertTrue(blend_face(result, points, prediction, pose))
        np.testing.assert_array_equal(result[100, 125], live[100, 125])

    def test_aperture_is_robust_to_roll_and_one_bad_landmark(self):
        points = landmarks()
        for ids in [*EYES, INNER_LIPS]:
            shape = points[ids]
            gap = _opening(shape)
            self.assertGreater(gap, 0)
            rotated = shape @ np.float32([[0, 2], [-2, 0]]) + 200
            self.assertAlmostEqual(_opening(rotated), gap, places=5)
            rotated[len(ids) // 4, 0] += 50
            self.assertAlmostEqual(_opening(rotated), gap, places=5)

    def test_skin_color_smoothing_preserves_light_and_dark_detail(self):
        live = np.full((64, 64, 3), 140, np.uint8)
        live[:, 32:] = 70
        generated = live.copy()
        generated[::2, :, 0] += 24
        generated[::2, :, 1] -= 12
        matched = _match_chroma(generated, live)
        self.assertLess(matched[:, 10, 0].std(), 2)
        self.assertGreater(matched[:, 31].mean() - matched[:, 32].mean(), 65)

    def test_reducing_a_large_face_averages_detail_without_pixel_phase_flicker(self):
        # Single point sampling turns alternating fine lines into a solid
        # dark or light patch depending on a one-pixel camera movement.
        stripes = np.tile(np.uint8([0, 255]), (520, 260))
        rgb = np.repeat(stripes[:, :, None], 3, axis=2)
        for shift in (0, 1):
            matrix = np.float32([[0.25, 0, -(4 + shift) / 4], [0, 0.25, -1]])
            crop = _sample_crop(rgb, matrix, 128)
            np.testing.assert_allclose(crop, 127.5, atol=1)
        identity = np.eye(2, 3, dtype=np.float32)
        np.testing.assert_array_equal(_sample_crop(rgb, identity, 128), rgb[:128, :128])

    def test_flat_skin_does_not_amplify_false_upscaler_patterns(self):
        skin = np.full((200, 200, 3), 120, np.uint8)
        generated = skin.copy()
        generated[::2] += 14
        change = _fine_detail(skin, generated, landmarks())
        region = np.s_[90:110, 45:58]
        raw = generated[region][..., 0]
        self.assertLess((raw + change[region]).std(), raw.std() * 0.8)

    def test_misplaced_generated_features_cannot_move_the_live_face(self):
        points = landmarks() * 0.6
        pixels = np.zeros((128, 128, 3), np.uint8)
        prediction = Prediction(pixels, points.copy(), pixels, Pose(0, 0))
        engine = Mock(_views=[])
        bad_fit = points.copy()
        bad_fit[INNER_LIPS] += 24
        engine._mesh.return_value = bad_fit
        FaceEngine._accept_prediction(engine, prediction)
        np.testing.assert_array_equal(prediction.points, points)

    def test_color_follows_each_cheek_without_washing_out_the_center(self):
        points = landmarks()
        pose = Pose(0, 0)
        # Opposite color casts make a global color correction insufficient.
        live = np.full((200, 200, 3), [165, 115, 82], np.uint8)
        live[:, 100:] = [81, 93, 133]
        lighting, aligned, support = aligned_face(live, points, 128, pose)
        portrait = np.full_like(lighting, [205, 157, 128])
        output = live.copy()
        prediction = Prediction(portrait, aligned, lighting, pose, support)
        self.assertTrue(blend_face(output, points, prediction, pose))
        opacity, _ = _face_masks(points, aligned, live.shape[:2])
        # Measure the visible part of the feather, away from eyes and lips.
        rim = (opacity[96] > 0.25) & (opacity[96] < 0.50)
        self.assertTrue(rim[:100].any() and rim[100:].any())
        error = np.abs(output[96, rim].astype(int) - live[96, rim])
        self.assertLess(error.max(), 7)
        # Sample flat skin on each side, clear of the sharp lighting step
        # where the texture pass intentionally keeps live contrast.
        for x in (90, 110):
            np.testing.assert_allclose(output[100, x], portrait[64, 64], atol=4)
        np.testing.assert_array_equal(output[opacity == 0], live[opacity == 0])

    def test_cropped_prediction_cannot_drag_padding_back_onto_the_face(self):
        live = np.full((200, 200, 3), [168, 125, 95], np.uint8)
        points = landmarks()
        pose = Pose(0, 0)
        for x, y, w, h in [(72, 0, 128, 200), (0, 0, 128, 200),
                           (0, 72, 200, 128), (0, 0, 200, 128)]:
            with self.subTest(x=x, y=y, w=w, h=h):
                clipped = live[y:y+h, x:x+w]
                shifted = points - np.float32([x, y])
                lighting, aligned, support = aligned_face(clipped, shifted, 128, pose)
                self.assertIsNotNone(support)
                texture = np.full_like(lighting, [235, 145, 104])
                texture[support == 0] = [0, 255, 255]
                prediction = Prediction(texture, aligned, lighting, pose, support)
                # While clipped, leave the outermost camera pixels intact.
                edge = clipped.copy()
                self.assertTrue(blend_face(edge, shifted, prediction, pose))
                np.testing.assert_array_equal(edge[[0, -1]], clipped[[0, -1]])
                np.testing.assert_array_equal(edge[:, [0, -1]], clipped[:, [0, -1]])
                # On re-entry, masked pixels stay live until the next update.
                output = live.copy()
                self.assertTrue(blend_face(output, points, prediction, pose))
                unseen = np.ones(live.shape[:2], bool)
                unseen[y:y+h, x:x+w] = False
                np.testing.assert_array_equal(output[unseen], live[unseen])
                self.assertGreater(output[100, 100, 0], 210)

    def test_complete_view_survives_clipping_and_mirror_flips_the_mask(self):
        points = landmarks() * 0.6
        pixels = np.zeros((128, 128, 3), np.uint8)
        support = np.ones((128, 128), np.float32)
        support[:, :54] = 0
        pose = Pose(40, 0)
        full = Prediction(pixels, points, pixels, pose)
        partial = Prediction(pixels, points, pixels, pose, support)
        engine = Mock(_views=[full], _prediction=None, _opposite=None)
        engine._mesh.return_value = None
        FaceEngine._accept_prediction(engine, partial)
        self.assertIs(engine._views[0], full)
        engine._views = [partial]
        flipped = FaceEngine._select_view(engine, Pose(-40, 0))
        np.testing.assert_array_equal(flipped.support, support[:, ::-1])
        FaceEngine._accept_prediction(engine, full)
        self.assertIs(engine._views[0], full)

    def test_enhancement_preserves_landmark_pixel_centers(self):
        points = landmarks() * 0.6
        lighting = np.zeros((128, 128, 3), np.uint8)
        for scale in (1, 4):
            pixels = np.zeros((128 * scale, 128 * scale, 3), np.uint8)
            prediction = Prediction(pixels, points.copy(), lighting, Pose(0, 0))
            engine = Mock(_views=[])
            engine._mesh.return_value = (points + 0.5) * scale - 0.5
            FaceEngine._accept_prediction(engine, prediction)
            self.assertIs(engine._mesh.call_args.args[0], pixels)
            np.testing.assert_allclose(prediction.points, points, atol=1e-5)

    def test_gaze_is_independent_of_head_roll_and_scale(self):
        points = landmarks()
        points[IRISES[0], 0] += 6
        rotated = points @ np.float32([[0, 2], [-2, 0]]) + 400
        for mesh in (points, rotated):
            np.testing.assert_allclose(_gaze(mesh, EYES[0], IRISES[0]), [0.15, 0], atol=1e-5)

    def test_blink_and_open_mouth_expose_current_frame(self):
        source = landmarks()
        live = source.copy()
        live[EYES[0], 1] = 76
        live[INNER_LIPS[11:], 1] += 16
        opacity, _ = _face_masks(live, source, (200, 200))
        self.assertLess(opacity[76, 66], 0.05)
        self.assertLess(opacity[143, 100], 0.05)
        self.assertGreater(opacity[102, 100], 0.95)

    def test_nose_motion_is_local_and_does_not_fold_the_warp(self):
        target = landmarks()
        generated = target.copy()
        generated[NOSE, 0] += 6
        source = expression_points(target, generated) * 0.6
        mapping = _sampling_map(target, source, (200, 200))
        self.assertIsNotNone(mapping)
        for index in [1, 98, 327, 33, 263, 61, 291]:
            x, y = target[index].round().astype(int)
            np.testing.assert_allclose(mapping[y, x], source[index], atol=0.75)
        dx = np.diff(mapping, axis=1)[:-1]
        dy = np.diff(mapping, axis=0)[:, :-1]
        determinant = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
        self.assertTrue((determinant > 0).all())

    @patch("face_swap.LIVE_TEXTURE", 1.0)
    def test_detail_preserves_flat_skin_and_limits_contrast(self):
        flat = np.full((200, 200, 3), 128, np.uint8)
        points = landmarks()
        self.assertFalse(_fine_detail(flat, flat, points).any())
        edge = flat.copy()
        edge[:, :100] = 0
        texture = _fine_detail(edge, flat, points)
        self.assertLess(texture[105, 99], 0)
        self.assertGreater(texture[105, 100], 0)
        self.assertLessEqual(np.abs(texture).max(), 20)


if __name__ == "__main__":
    unittest.main()
