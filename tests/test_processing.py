"""Characterization of the in-memory processing paths before extraction."""
import json
import subprocess
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import Mock, patch
from itertools import permutations

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tools.benchmark_processing import cases, processor, snapshot, variants
from contentsonly.image_processor import CalibratedImageProcessor, ProcessingConfig
from contentsonly.gui.calibration import CalibrationConfig
from contentsonly.core.processor import Processor
from contentsonly.results import Detection, Status
from contentsonly.gui.manual_crop import ManualCropConfig, ManualCropManager
from contentsonly.core.perspective_transform import PerspectiveTransformer


# OpenCV 5.1.0, original 44ac70e. Half-open pixel bounds, not human annotations.
BOUNDS = {
    "page": (78, 24, 562, 456),
    "large": (389, 190, 1533, 1252),
    "skew": (25, 0, 595, 473),
    "faint": (126, 0, 499, 480),
    "edge": (0, 0, 490, 446),
    "blank": (0, 0, 640, 480),
}


class Baseline(unittest.TestCase):
    def test_auto_pixels(self):
        obj = processor()
        for name, image, _ in cases():
            with self.subTest(case=name):
                original = image.copy()
                x0, y0, x1, y1 = BOUNDS[name]
                output = obj.process_single_image_from_array(image)
                np.testing.assert_array_equal(output, original[y0:y1, x0:x1])
                np.testing.assert_array_equal(image, original)

    def test_order_and_manual(self):
        obj = processor()
        _, image, corners = next(cases())
        manual = ManualCropManager(ManualCropConfig())
        manual.current_image = image
        for perm in permutations(corners):
            pts = np.array(perm)
            np.testing.assert_array_equal(obj.order_points(pts), corners)
            np.testing.assert_array_equal(PerspectiveTransformer.order_points(pts), corners)
            np.testing.assert_array_equal(CalibrationConfig()._order_points_for_size(pts), corners)
            manual.set_points(list(perm))
            np.testing.assert_array_equal(manual.crop_image(), image[85:395, 145:495])

    def test_perspective_variants(self):
        _, image, corners = next(cases())
        pts = np.array(corners)
        self.assertEqual(processor().four_point_transform(image, pts).shape, (310, 350, 3))
        self.assertEqual(PerspectiveTransformer().four_point_transform(image, pts).shape,
                         (280, 320, 3))

    def test_relaxed_repeats_edge_candidate(self):
        obj = processor()
        for name, image, _ in cases():
            if obj._find_by_edges(image) is None:
                self.assertIsNone(obj._find_with_relaxed_constraints(image), name)


class CoreTests(unittest.TestCase):
    def setUp(self):
        _, self.image, self.points = next(cases())

    def test_isolated_import(self):
        code = """
import sys
sys.path.insert(0, 'src')
from contentsonly.core.processor import Processor
Processor()
for module in ('tkinter', 'contentsonly.io.safe_output', 'contentsonly.detectors.neural_detector', 'ultralytics', 'torch'):
    assert module not in sys.modules, module
"""
        subprocess.run([sys.executable, "-c", code], check=True,
                       cwd=Path(__file__).resolve().parents[1], timeout=30)

    def test_result_and_mapping(self):
        obj = Processor()
        for name, image, _ in cases():
            with self.subTest(case=name):
                result = obj.process(image)
                self.assertEqual(result.status, Status.UNCHANGED if name == "blank" else Status.CROPPED)
                self.assertEqual(result.bounds, BOUNDS[name])
                self.assertEqual(result.source_size, image.shape[1::-1])
                self.assertFalse(np.shares_memory(result.image, image))
                self.assertEqual(result.corners.shape, (4, 2))
                self.assertEqual(result.method, "light_on_dark")
                x, y = result.map_to_source(5, 6)
                np.testing.assert_array_equal(result.image[6, 5], image[y, x])

    def test_miss_and_error(self):
        obj = Processor()
        with patch.object(obj, "detect", return_value=Detection(None)):
            result = obj.process(self.image)
            self.assertEqual(result.status, Status.NOT_FOUND)
            self.assertEqual(result.diagnostics[0].code, "no_contour")
            self.assertIsNone(result.image)
            with self.assertRaises(ValueError):
                result.map_to_source(0, 0)
        with patch.object(obj, "detect", side_effect=RuntimeError("test failure")):
            result = obj.process(self.image)
            self.assertEqual(result.status, Status.FAILED)
            self.assertIn("test failure", result.diagnostics[0].message)

    def test_input_contract(self):
        with self.assertRaises(TypeError):
            Processor().process(self.image.astype(float))
        with self.assertRaises(ValueError):
            Processor().process(self.image[:, :, 0])

    def test_neural_thresholds(self):
        model = Mock(is_available=True)
        model.detect_document.side_effect = [None, np.array(self.points)]
        result = Processor(neural_detector=model).process(self.image)
        self.assertEqual(result.method, "neural")
        self.assertEqual(result.bounds, (145, 85, 495, 395))
        self.assertEqual([c.kwargs["conf_threshold"] for c in model.detect_document.call_args_list],
                         [0.7, 0.5])

    def test_fallback(self):
        model = Mock(is_available=True)
        model.detect_document.return_value = None
        result = Processor(neural_detector=model).process(self.image)
        self.assertEqual(result.method, "light_on_dark")
        self.assertEqual(result.diagnostics[0].code, "neural_miss")
        self.assertEqual(model.detect_document.call_count, 5)


class LazyTests(unittest.TestCase):
    def test_manual_session(self):
        _, image, points = next(cases())
        config = CalibrationConfig()
        manual = ManualCropManager(ManualCropConfig(), config)
        manual.current_image = image
        manual.current_points = points
        with patch("contentsonly.image_processor.NeuralDocumentDetector") as factory:
            factory.return_value.is_available = False
            manual.crop_image()
            manual.get_suggested_points()
            factory.assert_not_called()
            config.calibrated = True
            manual.get_suggested_points()
            manual.get_suggested_points()
            factory.assert_called_once_with()

    def test_real_adapter_with_synthetic_prediction(self):
        from types import SimpleNamespace
        from contentsonly.detectors.neural_detector import NeuralDocumentDetector
        _, image, points = next(cases())
        keypoints = Mock()
        keypoints.cpu.return_value.numpy.return_value = np.array(points, np.float32)
        box = Mock()
        box.cpu.return_value.numpy.return_value = np.array([160, 100, 480, 380], np.float32)
        model = Mock(side_effect=[
            [SimpleNamespace(keypoints=SimpleNamespace(data=[keypoints]))],
            [SimpleNamespace(boxes=[SimpleNamespace(xyxy=[box])])],
        ])
        with patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=lambda _: model)):
            detector = NeuralDocumentDetector(model_path=__file__)
        obj = Processor(neural_detector=detector)
        for expected in ("pose", "bbox"):
            result = obj.process(image)
            self.assertEqual(result.method, expected)
            self.assertEqual(result.bounds, (145, 85, 495, 395))


class Integration(unittest.TestCase):
    def test_calibrated_variants(self):
        _, image, pts = next(cases())
        obj = processor()
        state = np.random.get_state()
        try:
            np.random.seed(1729)
            obj.calibration_config.analyze_calibration_image(image, pts)
        finally:
            np.random.set_state(state)
        reference = Path(__file__).with_name("variants_44ac70e.json")
        expected = json.loads(reference.read_text(encoding="utf-8"))
        self.assertEqual(len(expected), 16)
        actual = [snapshot(obj, sample) for sample in variants()]
        self.assertEqual(actual, expected)

    def test_batch_pixels_and_skips(self):
        obj = CalibratedImageProcessor(ProcessingConfig(), CalibrationConfig())
        with tempfile.TemporaryDirectory() as root:
            src, dst = Path(root) / "in", Path(root) / "out"
            src.mkdir()
            _, image, _ = next(cases())
            path = src / "Лист__01.PNG"
            ok, data = cv2.imencode(".png", image)
            self.assertTrue(ok)
            path.write_bytes(data.tobytes())
            self.assertTrue(cv2.imwrite(str(src / "blank.png"), np.full_like(image, 36)))
            raw = path.read_bytes()
            # Disable model initialization explicitly, even on a workstation with weights.
            with patch.object(obj, "_get_detector", return_value=None):
                stats = obj.process_folder(src, dst)
                repeat = obj.process_folder(src, dst)
            self.assertEqual((stats["processed"], stats["skipped"], stats["failed"]), (1, 1, 0))
            self.assertEqual(repeat["skipped"], 2)
            self.assertFalse((dst / "blank.png").exists())
            self.assertEqual(raw, path.read_bytes())
            saved = np.frombuffer((dst / path.name).read_bytes(), dtype=np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(saved, cv2.IMREAD_COLOR), image[24:456, 78:562])

    def test_calibration_and_early_exit(self):
        _, image, pts = next(cases())
        cfg = CalibrationConfig()
        state = np.random.get_state()
        try:
            np.random.seed(1729)
            cfg.analyze_calibration_image(image, pts)
        finally:
            np.random.set_state(state)
        obj = Processor(cfg)
        with patch.object(cv2, "adaptiveThreshold", wraps=cv2.adaptiveThreshold) as adaptive:
            result = obj.process(image)
            adaptive.assert_not_called()
        self.assertEqual(result.bounds, BOUNDS["page"])
        self.assertEqual(len(list(obj._light_masks(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))), 11)
