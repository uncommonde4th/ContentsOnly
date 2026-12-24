"""Model selection and source-space geometry, without external weights or a display."""
from dataclasses import asdict, replace
import hashlib
import json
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
from contentsonly.detectors.adapters import CornerDetector
from contentsonly.image_processor import CalibratedImageProcessor, ProcessingConfig
from contentsonly.gui.manual_crop import ManualCropManager, ManualCropConfig
from contentsonly.detectors.outlines import paper_detection
from contentsonly.detectors.registry import BUILTINS, Registry
from contentsonly.results import Detection, Status


class Detectors(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.registry = Registry(self.root, self.root)
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.image[100:380, 160:480] = 220
        self.mask = self.image[:, :, 0].copy()
        self.prediction = paper_detection(self.mask, .94)
        self.paper = Mock()
        self.paper.detect.return_value = self.prediction

    def install(self):
        files = {}
        for role in ("encoder", "decoder"):
            name = role + ".pt"
            data = role.encode()
            (self.root / name).write_bytes(data)
            files[role] = (name, hashlib.sha256(data).hexdigest())
        manifest = replace(BUILTINS["seg62"], files=files, name="Test", version="2")
        (self.root / "sample.json").write_text(json.dumps(asdict(manifest)))
        return Registry(self.root, self.root)

    def test_registration_lazy_load_and_switch(self):
        registry = self.install()
        self.assertIn("sample", registry.available())
        module = Mock()
        module.PaperDetector.return_value = self.paper
        with patch.dict(sys.modules, {"contentsonly.detectors.segmentation": module}):
            p = registry.processor("sample", device="cuda")
            module.PaperDetector.assert_not_called()
            for _ in range(2):
                result = p.process(self.image, safe=True)
                self.assertEqual((result.model, result.version, result.device), ("Test", "2", "cuda"))
            module.PaperDetector.assert_called_once_with(registry.paths("sample"), "cuda")
            registry.bind(p, "heuristics")
            self.assertEqual(p.detect(self.image).model, "heuristics")
            self.assertEqual(self.paper.detect.call_count, 2)

    def test_incompatible_recipes_and_ids(self):
        original = BUILTINS["pose"]
        for manifest in (replace(original, architecture="module:exec"),
                         replace(original, files={"weights": ("../other.pt", "0"*64)}),
                         replace(original, preprocessing="other")):
            with self.assertRaises(ValueError):
                self.registry.register("sample", manifest)
        with self.assertRaises(ValueError):
            self.registry.register("pose", original)
        with self.assertRaises(ValueError):
            self.registry.processor("unknown")
        with self.assertRaises(ValueError):
            self.registry.processor(device="unknown")
        (self.root / "broken.json").write_text("{")
        self.assertIn("broken.json", Registry(self.root).errors)

    def test_both_files_checked_before_loading(self):
        for role in ("encoder", "decoder"):
            registry = self.install()
            registry.paths("sample")[role].write_bytes(b"damaged")
            module = Mock()
            with patch.dict(sys.modules, {"contentsonly.detectors.segmentation": module}):
                result = registry.processor("sample").process(self.image, safe=True)
                self.assertEqual(result.model, "heuristics")
                self.assertIn("SHA-256", result.diagnostics[0].message)
                module.PaperDetector.assert_not_called()

    def test_missing_and_no_ml(self):
        p = self.registry.processor()
        result = p.process(self.image, safe=True)
        self.assertEqual(result.model, "heuristics")
        self.assertEqual([x.code for x in result.diagnostics[:2]], ["model_unavailable"] * 2)
        with patch.dict(sys.modules, {"contentsonly.detectors.segmentation": None, "torch": None}):
            result = self.install().processor("sample").process(self.image, safe=True)
            self.assertEqual(result.model, "heuristics")
            self.assertEqual(result.diagnostics[0].code, "model_unavailable")

    def test_auto_fallback_to_pose_is_visible_and_cached(self):
        pose = Mock()
        pose.detect.return_value = Detection(self.prediction.contour, "pose", confidence=.8)
        with patch.object(self.registry, "_load", side_effect=[OSError("decoder missing"), pose]) as load:
            p = self.registry.processor()
            for _ in range(2):
                result = p.process(self.image, safe=True)
                self.assertEqual(result.model, "YOLO Pose")
                self.assertIn("decoder missing", result.diagnostics[0].message)
            self.assertEqual(load.call_count, 2)

    def test_inference_failure_requires_review(self):
        self.paper.detect.side_effect = RuntimeError("device error")
        with patch.object(self.registry, "_load", return_value=self.paper):
            result = self.registry.processor("seg62").process(self.image, safe=True)
        self.assertEqual(result.status, Status.NEEDS_REVIEW)
        self.assertIsNone(result.image)
        self.assertEqual(result.diagnostics[0].code, "inference_error")

    def test_pose_and_segmentation_contract(self):
        backend = Mock(is_available=True, last_method="pose", last_confidence=.87)
        backend.detect_document.return_value = self.prediction.contour.reshape(4, 2)
        before = self.image.copy()
        for detector, score in ((CornerDetector(backend), .87), (self.paper, .94)):
            p = Processor(detector=detector)
            d = p.detect(self.image)
            self.assertIsInstance(d, Detection)
            self.assertEqual(d.confidence, score)
            np.testing.assert_array_equal(d.contour, self.prediction.contour)
            r = p.process(self.image)
            self.assertEqual(r.bounds, (145, 85, 495, 395))
            self.assertFalse(np.shares_memory(r.image, self.image))
            np.testing.assert_array_equal(self.image, before)

    def test_pages_use_union_without_auto_save(self):
        mask = self.mask.copy()
        mask[:, 300:340] = 0
        d = paper_detection(mask)
        self.assertEqual(len(d.contours), 2)
        np.testing.assert_array_equal(d.contour, self.prediction.contour)
        self.paper.detect.return_value = d
        result = Processor(detector=self.paper).process(self.image, safe=True)
        self.assertEqual(result.status, Status.NEEDS_REVIEW)
        self.assertIn("multiple_predictions", [note.code for note in result.diagnostics])
        self.assertIsNone(result.image)

    def test_empty_mask_preserves_full_proposal(self):
        self.paper.detect.return_value = paper_detection(np.zeros_like(self.mask))
        with patch.object(self.registry, "_load", return_value=self.paper):
            result = self.registry.processor().process(self.image, safe=True)
        self.assertEqual(result.status, Status.NEEDS_REVIEW)
        self.assertEqual(result.bounds, (0, 0, 640, 480))
        self.assertEqual(result.diagnostics[0].code, "invalid_prediction")

    def test_gui_config_hints_and_batch_use_same_model(self):
        gui = app.DocumentScannerApp.__new__(app.DocumentScannerApp)
        gui.model_keys = ["auto", "seg62"]
        gui.model_choice = Mock()
        gui.model_choice.current.return_value = 1
        gui.model_status = Mock()
        gui.processing_config = ProcessingConfig()
        manager = gui.manual_crop_manager = ManualCropManager(ManualCropConfig())
        manager.processing_config = gui.processing_config
        manager.current_image = self.image
        manager._hint_processor = Mock()
        gui.select_model()
        self.assertIsNone(manager._hint_processor)
        src = self.root / "input"
        src.mkdir()
        original = src / "frame.png"
        self.assertTrue(cv2.imwrite(str(original), self.image))
        raw = original.read_bytes()
        with patch.object(Registry, "_load", return_value=self.paper) as load:
            points = manager.get_suggested_points()
            expected = self.registry.processor("seg62").detect(self.image)
            np.testing.assert_array_equal(points, expected.contour.reshape(4, 2))
            processor = CalibratedImageProcessor(gui.processing_config, None)
            stats = processor.process_folder(src, self.root / "out")
            self.assertEqual(stats["models"], {"Seg62": 1})
            self.assertTrue(all(call.args == ("seg62", "cpu") for call in load.call_args_list))
            self.assertEqual(original.read_bytes(), raw)

    def test_batch_diagnostics_include_filename(self):
        src = self.root / "input"
        src.mkdir()
        cv2.imwrite(str(src / "page.png"), self.image)
        processor = CalibratedImageProcessor(ProcessingConfig("seg62"), None)
        with patch.object(Registry, "_load", side_effect=ValueError("broken")):
            stats = processor.process_folder(src, self.root / "out")
        self.assertEqual(stats["models"], {"heuristics": 1})
        self.assertEqual(stats["fallbacks"][0]["file"], "page.png")
        self.assertIn("broken", stats["fallbacks"][0]["message"])
