"""Verify processor selection and quality passes without GPU hardware or models."""

from concurrent.futures import Future
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from devices import CPU, Device
from face_swap import TrackedFrame
import inference
from processing import FaceWorker
from synthesis import Portrait, Prediction, Synthesizer
from tracking import Pose


INTEGRATED = Device("Intel Iris Xe Graphics", 0, 128)
DEDICATED = Device("NVIDIA GeForce MX330", 1, 1968)


class ProcessingModeTests(TestCase):
    @patch("inference.GPU_AVAILABLE", True)
    @patch("inference.ort.InferenceSession")
    def test_passes_dxgi_index_and_rejects_silent_fallback(self, create):
        model = create.return_value
        model.get_providers.return_value = [inference.DIRECTML, "CPUExecutionProvider"]
        inference.session("test.onnx", 2, DEDICATED)
        args = create.call_args.kwargs
        self.assertEqual(args["providers"][0], (inference.DIRECTML, {"device_id": 1}))
        self.assertFalse(args["sess_options"].enable_mem_pattern)
        self.assertEqual(args["sess_options"].execution_mode,
                         inference.ort.ExecutionMode.ORT_SEQUENTIAL)
        model.disable_fallback.assert_called_once()
        model.get_providers.return_value = ["CPUExecutionProvider"]
        with self.assertRaises(inference.DeviceError):
            inference.session("test.onnx", 2, INTEGRATED)

    @patch("synthesis.LIVE_IDENTITY_SUPPRESSION", 0.2)
    def test_camera_identity_adjustment_respects_turns_and_original_photo(self):
        synth = Synthesizer.__new__(Synthesizer)
        synth.size = 512
        synth.converter = Mock()
        synth.converter.run.return_value = [np.float32([[1, 0]])]
        synth._descriptor = Mock(return_value=np.float32([[0, 1]]))
        live = np.zeros((512, 512, 3), np.uint8)
        points = np.zeros((478, 2), np.float32)
        points[[33, 133, 362, 263, 1, 61, 291]] = [[130, 210], [210, 210],
            [290, 210], [370, 210], [250, 290], [180, 380], [320, 380]]
        reference = Portrait(np.float32([[1, 0]]), sim_features=np.float32([[4, 0]]))
        front = synth._identity(live, points, reference, Pose(0, 0))
        self.assertEqual(synth._descriptor.call_args.args[0].shape, (112, 112, 3))
        self.assertAlmostEqual(np.linalg.norm(front), 1, places=5)
        self.assertLess(front[0, 1], 0)
        side = synth._identity(live, points, reference, Pose(50, 0))
        np.testing.assert_array_equal(side, [[1, 0]])
        np.testing.assert_array_equal(reference.identity, [[1, 0]])
        synth._descriptor.assert_called_once()

    @patch("synthesis.LIVE_IDENTITY_SUPPRESSION", 0)
    @patch("synthesis.GPU_IDENTITY_REFINEMENT", 0.5)
    @patch("devices.HYBRID_VRAM_LIMIT_MB", 2048)
    def test_pass_counts_and_mirror_alignment(self):
        # A left-to-right gradient catches a missing flip in the second pass.
        live = np.zeros((512, 512, 3), np.uint8)
        live[:] = np.repeat(np.arange(256, dtype=np.uint8), 2)[None, :, None]

        def generate(outputs, inputs):
            target = inputs["target"]
            self.assertEqual(target.shape, (1, 3, 512, 512))
            self.assertEqual((target.min(), target.max()), (0, 1))
            self.assertEqual(outputs, ["output"])
            return [target.copy()]

        def enhance(_, inputs):
            return [inputs["input"].repeat(4, axis=2).repeat(4, axis=3)]

        for device, swaps, enhancements in [(CPU, 1, 1), (INTEGRATED, 2, 2), (DEDICATED, 1, 2)]:
            with self.subTest(device=device):
                synth = Synthesizer.__new__(Synthesizer)
                synth.device = device
                synth.size = 512
                synth.converter = Mock()
                synth.converter.run.return_value = [np.ones((1, 512), np.float32)]
                synth.generator = Mock()
                synth.enhancer = Mock()
                synth.generator.run.side_effect = generate
                synth.enhancer.run.side_effect = enhance
                portrait = Portrait(np.ones((1, 512), np.float32), sim_features=np.ones((1, 512), np.float32))
                initial = Future()
                result = synth._generate(live, np.zeros((478, 2)), portrait, Pose(0, 0),
                                         initial=initial)
                self.assertEqual(synth.generator.run.call_count, swaps)
                self.assertEqual(synth.enhancer.run.call_count, enhancements)
                np.testing.assert_array_equal(initial.result(timeout=1).pixels, live)
                self.assertEqual(result.size, 512)
                self.assertEqual(result.pixels.shape, (1024, 1024, 3))
                np.testing.assert_allclose(result.pixels, cv2.resize(live, (1024, 1024)), atol=1)

    def test_raw_encoder_magnitudes_reach_the_identity_converter(self):
        synth = Synthesizer.__new__(Synthesizer)
        synth.encoder = Mock()
        synth.converter = Mock()
        synth.encoder.run.side_effect = [[np.float32([[4, 0]])], [np.float32([[0, 8]])]]
        synth.converter.run.return_value = [np.float32([[3, 4]])]
        embedding = synth._descriptor(np.zeros((112, 112, 3), np.uint8))
        np.testing.assert_array_equal(synth.converter.run.call_args.args[1]["input"], [[3, 2]])
        np.testing.assert_allclose(embedding, [[0.6, 0.8]])

    @patch("synthesis.REUSE_STABLE_TEXTURE", True)
    @patch("synthesis._alignment")
    def test_only_equivalent_full_views_reuse_a_completed_texture(self, align):
        synth = Synthesizer.__new__(Synthesizer)
        synth.size = 512
        synth._pool = Mock()
        synth._pending = synth._last_request = None
        synth._initial = Future()
        frame = np.full((640, 640, 3), 110, np.uint8)
        points = np.full((478, 2), 320, np.float32)
        align.return_value = np.float32([[1, 0, -64], [0, 1, -64]])
        portrait = Portrait(np.zeros((1, 512), np.float32))
        pose = Pose(0, 0)
        result = Prediction(frame, points, frame, pose)

        def submit(*_):
            job = Future()
            job.set_result(result)
            return job

        synth._pool.submit.side_effect = submit

        def update():
            return synth.update(frame, points, portrait, pose)

        self.assertIsNone(update())
        self.assertIs(update(), result)
        self.assertIsNone(update())
        self.assertEqual(align.call_args.args[1], 512)
        self.assertEqual(synth._pool.submit.call_args.args[1].shape, (512, 512, 3))
        self.assertEqual(synth._pool.submit.call_count, 1)
        points[13, 1] += 4
        update()
        frame += 10
        update()
        pose = Pose(12, 0)
        update()
        self.assertEqual(synth._pool.submit.call_count, 4)
        synth.reset()
        update()
        self.assertEqual(synth._pool.submit.call_count, 5)

    @patch("synthesis.LIVE_IDENTITY_SUPPRESSION", 0)
    def test_classic_uses_signed_pixels_and_preserves_mask_in_both_previews(self):
        synth = Synthesizer.__new__(Synthesizer)
        synth.size, synth.device, synth.converter = 256, CPU, None
        synth.generator, synth.enhancer = Mock(), Mock()
        live = np.empty((256, 256, 3), np.uint8)
        live[:] = np.arange(256, dtype=np.uint8)[None, :, None]
        mask = np.zeros((1, 1, 256, 256), np.float32)
        mask[:, :, 20:-20, 20:-20] = 1
        synth.generator.run.side_effect = lambda _, inputs: [inputs["target"], mask]
        synth.enhancer.run.side_effect = lambda _, inputs: [
            inputs["input"].repeat(4, axis=2).repeat(4, axis=3)
        ]
        initial = Future()
        portrait = Portrait(np.float32([[1, 0]]))
        final = synth._generate(live, np.zeros((478, 2)), portrait, Pose(0, 0), initial=initial)
        outputs, inputs = synth.generator.run.call_args.args
        self.assertEqual(outputs, ["output", "mask"])
        self.assertEqual((inputs["target"].min(), inputs["target"].max()), (-1, 1))
        np.testing.assert_array_equal(initial.result(timeout=1).pixels, live)
        self.assertEqual(final.pixels.shape, (1024, 1024, 3))
        self.assertEqual(final.size, 256)
        self.assertIs(initial.result().mask, final.mask)
        self.assertLess(final.mask[0, 128], 0.01)
        self.assertGreater(final.mask[128, 128], 0.99)

    @patch("synthesis.LIVE_IDENTITY_SUPPRESSION", 0)
    @patch("synthesis.aligned_face")
    def test_switching_reuses_one_portrait_with_model_specific_identity(self, align):
        synth = Synthesizer.__new__(Synthesizer)
        synth.encoder = Mock()
        synth.encoder.run.side_effect = [[np.float32([[4, 0]])], [np.float32([[0, 8]])]]
        frame = np.zeros((112, 112, 3), np.uint8)
        points = np.zeros((478, 2))
        align.return_value = frame, points, None
        portrait = synth.encode(frame, points)
        synth.converter = None
        classic = synth._identity(frame, points, portrait, Pose(0, 0))
        np.testing.assert_allclose(classic, np.array([[3, 1]]) / np.sqrt(10))
        synth.converter = Mock()
        synth.converter.run.return_value = [np.float32([[0, 1]])]
        result = synth._identity(frame, points, portrait, Pose(0, 0))
        np.testing.assert_array_equal(synth.converter.run.call_args.args[1]["input"], [[3, 2]])
        np.testing.assert_array_equal(result, [[0, 1]])
        self.assertEqual(synth.encoder.run.call_count, 2)

    def test_first_native_preview_is_consumed_once_and_cannot_cross_a_reset(self):
        synth = Synthesizer.__new__(Synthesizer)
        synth._pending = Future()
        synth._initial = Future()
        preview = Mock(spec=Prediction)
        synth._initial.set_result(preview)
        args = (Mock(), Mock(), Mock(), Pose(0, 0))
        self.assertIs(synth.update(*args), preview)
        self.assertIsNone(synth.update(*args))
        synth.reset()
        # A different portrait is selected while a worker is still running.
        old_preview = synth._initial
        synth._pending = Future()
        synth._pending.set_running_or_notify_cancel()
        synth.reset()
        synth._pending = Future()
        old_preview.set_result(preview)
        self.assertIsNone(synth.update(*args))

    def test_filtered_texture_is_cached_without_downsizing_the_source(self):
        large = np.zeros((1024, 1024, 3), np.uint8)
        prediction = Prediction(large, np.zeros((478, 2)), large[:256, :256], Pose(0, 0))
        first = prediction.texture(389)
        self.assertGreaterEqual(first.shape[0], 389)
        self.assertIs(prediction.texture(391), first)
        self.assertIs(prediction.texture(1024), large)

    def test_tracking_can_overlap_a_render_without_reordering_results(self):
        worker = FaceWorker()
        worker.engine = Mock()
        image = QImage(64, 64, QImage.Format.Format_RGB888)
        entered, release = Event(), Event()
        frame = Mock(spec=TrackedFrame, original=image)

        def delayed():
            entered.set()
            release.wait(timeout=3)
            return image, "Face swap active"

        frame.render.side_effect = delayed
        worker.engine.track_frame.side_effect = [frame, (image, "Looking for a face")]
        results, ready = [], []
        worker.processed.connect(lambda n, _, status: results.append((n, status)),
                                 Qt.ConnectionType.DirectConnection)
        worker.ready.connect(lambda: ready.append(True), Qt.ConnectionType.DirectConnection)
        try:
            worker.process(1, image, Mock(), "Face")
            self.assertTrue(entered.wait(timeout=2))
            self.assertEqual(ready, [True])
            self.assertFalse(results)
            release.set()
            worker.process(2, image, Mock(), "Face")
            self.assertEqual(results, [(1, "Face swap active"), (2, "Looking for a face")])
            self.assertEqual(len(ready), 2)
        finally:
            release.set()
            worker.close()

    @patch("processing.FaceEngine")
    def test_device_failure_returns_to_cpu(self, engine):
        worker = FaceWorker()
        changes = []
        worker.device_changed.connect(lambda device, msg: changes.append((device, msg)))
        engine.return_value.load_synthesizer.side_effect = inference.DeviceError("GPU failed")
        with self.assertLogs(level="ERROR"):
            worker.select_device(INTEGRATED)
        self.assertEqual(changes[0][0], CPU)
        self.assertIn("CPU", changes[0][1])
        self.assertIsNone(worker.engine)
        engine.return_value.close.assert_called_once()
