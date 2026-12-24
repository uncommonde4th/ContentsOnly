"""Regression cases for geometry, calibration and desktop batches."""
from itertools import permutations
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contentsonly.gui import app
from contentsonly.core.processor import Processor
from contentsonly.core.geometry import order_points
from contentsonly.core.profile import CalibrationConfig
from contentsonly.io.safe_output import run_batch


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((500, 600, 3), np.uint8)
        self.image[50:450, 100:500] = 220
        self.detector = Mock(is_available=True, last_method="pose", last_error=None)
        self.processor = Processor(neural_detector=self.detector)

    def test_diamond_keeps_all_corners(self):
        points = [(100, 0), (200, 100), (100, 200), (0, 100)]
        for order in permutations(points):
            np.testing.assert_array_equal(order_points(order), points)

    def test_invalid_predictions_do_not_invent_a_crop(self):
        for points in [
            [(100, 100), (500, 100), (500, 400), (500, 400)],
            [(100, 100), (500, 100), (500, 400)],
            [(100, 100), (500, 100), (200, 150), (100, 400)],
            [(100, 100), (500, 100), (500, np.nan), (100, 400)],
        ]:
            with self.subTest(points=points):
                self.detector.detect_document.return_value = np.array(points)
                result = self.processor.process(self.image)
                self.assertEqual(result.diagnostics[0].code, "invalid_prediction")
                self.assertEqual(result.method, "light_on_dark")
                self.assertGreater(result.bounds[3], 440)

    def test_error_falls_back_without_repeating_failed_inference(self):
        for raises in (True, False):
            detect = self.detector.detect_document
            detect.reset_mock()
            detect.side_effect = RuntimeError("device") if raises else None
            detect.return_value = None
            self.detector.last_error = "device"
            result = self.processor.process(self.image)
            detect.assert_called_once()
            self.assertEqual(result.method, "light_on_dark")
            self.assertEqual(result.diagnostics[0].code, "inference_error")
            self.assertEqual(result.diagnostics[0].message, "device")

    def test_repeated_calibration_samples(self):
        image = np.random.default_rng(42).integers(0, 255, self.image.shape, dtype=np.uint8)
        config = CalibrationConfig()
        points = [(150, 100), (450, 100), (450, 400), (150, 400)]
        config.analyze_calibration_image(image, points)
        samples = np.array(config.bg_samples)
        self.assertGreater(len(samples), 8)
        config.analyze_calibration_image(image, points)
        np.testing.assert_array_equal(samples, config.bg_samples)


class BatchTests(unittest.TestCase):
    def test_corruption_in_long_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = [root / f"{i}.jpg" for i in range(201)]
            data = cv2.imencode(".jpg", np.full((32, 32, 3), 123, np.uint8))[1].tobytes()
            for i, path in enumerate(files):
                path.write_bytes(b"broken" if i == 100 else data)
            progress = []
            stats = run_batch(files, root / "out", lambda a, _: a[1:-1], 90, False,
                              lambda i, *_: progress.append(i))
            self.assertEqual(progress, list(range(1, 202)))
            self.assertEqual((stats["processed"], stats["failed"], stats["skipped"]), (200, 1, 0))
            self.assertEqual(stats["issues"][0]["file"], "100.jpg")
            self.assertFalse((root / "out/100.jpg").exists())
            self.assertEqual(files[100].read_bytes(), b"broken")
            self.assertEqual(cv2.imread(str(root / "out/200.jpg")).shape, (30, 32, 3))

    def test_manual_sample_updates_batch_availability(self):
        gui = app.DocumentScannerApp.__new__(app.DocumentScannerApp)
        gui.manual_crop_manager = manager = Mock()
        manager.current_points = [(1, 1)] * 4
        manager.current_path = Path("example.jpg")
        manager.save_warning = None
        gui.manual_crop_output_var = Mock()
        gui.manual_crop_output_var.get.return_value = "out"
        gui.manual_crop_overwrite_var = Mock()
        gui.manual_crop_compression_var = Mock()
        gui._show_manual = Mock()
        gui.update_calibration_status = Mock()
        gui.save_manual_crop()
        gui.update_calibration_status.assert_called_once()
        self.assertIs(gui.calibration_config, manager.calibration_manager.config)

    def test_toggle_cannot_start_second_worker_or_redirect_first(self):
        gui = app.DocumentScannerApp.__new__(app.DocumentScannerApp)
        gui.processing = False
        gui.processing_config = app.ProcessingConfig()
        gui.calibration_config = CalibrationConfig()
        gui.calibration_manager = app.CalibrationManager(gui.calibration_config)
        gui.progress_bar = {}
        for name in ("root", "process_btn", "progress_var", "progress_filename_var",
                     "process_status_var"):
            setattr(gui, name, Mock())
        for name, value in (("process_input", "source"), ("process_output", "target"),
                            ("process_overwrite", False), ("enable_cropping", False)):
            setattr(gui, name + "_var", Mock())
            getattr(gui, name + "_var").get.return_value = value
        with patch("contentsonly.gui.app.threading.Thread") as thread, patch("contentsonly.gui.app.images", return_value=[]), \
                patch("contentsonly.gui.app.messagebox") as dialogs, patch("contentsonly.gui.app.run_batch") as batch:
            batch.return_value = dict(processed=1, skipped=0, failed=0, issues=[])
            gui.start_processing()
            gui.process_output_var.get.return_value = "different"
            gui.on_cropping_toggle()
            gui.process_btn.config.assert_called_with(state="disabled")
            gui.start_processing()
            thread.assert_called_once()
            thread.call_args.kwargs["target"]()
            gui.root.after.call_args.args[1]()
            self.assertFalse(gui.processing)
            self.assertEqual(batch.call_args.args[1], "target")
            self.assertIn("target", dialogs.showinfo.call_args.args[1])
