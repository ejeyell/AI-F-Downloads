"""Verify processor selection and quality passes without GPU hardware or models."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from devices import CPU, Device
import inference
from processing import FaceWorker
from synthesis import Portrait, Synthesizer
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
        synth._descriptor = Mock(return_value=np.float32([[0, 1]]))
        live = np.zeros((128, 128, 3), np.uint8)
        reference = Portrait(np.float32([[1, 0]]))
        front = synth._identity(live, reference, Pose(0, 0))
        self.assertAlmostEqual(np.linalg.norm(front), 1, places=5)
        self.assertLess(front[0, 1], 0)
        side = synth._identity(live, reference, Pose(50, 0))
        np.testing.assert_array_equal(side, [[1, 0]])
        np.testing.assert_array_equal(reference.identity, [[1, 0]])
        synth._descriptor.assert_called_once()

    @patch("synthesis.LIVE_IDENTITY_SUPPRESSION", 0)
    @patch("synthesis.GPU_IDENTITY_REFINEMENT", 0.5)
    @patch("devices.HYBRID_VRAM_LIMIT_MB", 2048)
    def test_pass_counts_and_mirror_alignment(self):
        # A left-to-right gradient catches a missing flip in the second pass.
        live = np.zeros((128, 128, 3), np.uint8)
        live[:, :, 0] = np.arange(128)
        for device, swaps, enhancements in [(CPU, 1, 1), (INTEGRATED, 2, 2), (DEDICATED, 1, 2)]:
            with self.subTest(device=device):
                synth = Synthesizer.__new__(Synthesizer)
                synth.device = device
                synth.generator = Mock()
                synth.enhancer = Mock()
                synth.generator.run.side_effect = lambda _, inputs: [inputs["target"].copy()]
                synth.enhancer.run.side_effect = lambda _, inputs: [inputs["input"].copy()]
                portrait = Portrait(np.ones((1, 512), np.float32))
                result = synth._generate(live, np.zeros((478, 2)), portrait, Pose(0, 0))
                self.assertEqual(synth.generator.run.call_count, swaps)
                self.assertEqual(synth.enhancer.run.call_count, enhancements)
                np.testing.assert_array_equal(result.pixels, live)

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
