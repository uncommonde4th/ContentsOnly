"""Conservative proposals and explicit review confirmations, without model weights."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contentsonly.core.processor import Processor
from contentsonly.image_processor import CalibratedImageProcessor, ProcessingConfig
from contentsonly.gui.manual_crop import ManualCropConfig, ManualCropManager
from contentsonly.results import Detection, Status


def rectangle(left, top, right, bottom):
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.int32)


def frame():
    image = np.full((480, 640, 3), 28, np.uint8)
    image[90:390, 100:300] = 220
    return image


def detector(points):
    model = Mock(is_available=True, last_error=None, last_method="pose")
    model.detect_document.return_value = points
    return model


class GuardTests(unittest.TestCase):
    def proposal(self, image, points):
        model = detector(points)
        result = Processor(neural_detector=model).process(image, safe=True)
        model.detect_document.assert_called_once()
        return result

    def assert_review(self, result, reason):
        self.assertEqual(result.status, Status.NEEDS_REVIEW)
        self.assertIn(reason, [note.code for note in result.diagnostics])
        self.assertIsNone(result.image)

    def test_spread_covers_both_pages(self):
        image = frame()
        image[85:395, 350:545] = 200
        result = self.proposal(image, rectangle(100, 90, 300, 390))
        self.assert_review(result, "multiple_regions")
        x, y, u, v = result.bounds
        self.assertLessEqual(x, 100)
        self.assertLessEqual(y, 85)
        self.assertGreaterEqual(u, 545)
        self.assertGreaterEqual(v, 395)

    def test_secondary_model_box_is_not_lost_or_reused(self):
        from types import SimpleNamespace
        from contentsonly.detectors.neural_detector import NeuralDocumentDetector

        points = Mock()
        points.cpu.return_value.numpy.return_value = rectangle(100, 90, 300, 390)
        boxes = MagicMock()
        boxes.__len__.return_value = 2
        secondary = boxes.xyxy.__getitem__.return_value
        secondary.cpu.return_value.numpy.return_value = np.array([[370, 90, 550, 385]])
        model = NeuralDocumentDetector.__new__(NeuralDocumentDetector)
        model.is_available = True
        keypoints = SimpleNamespace(data=[points])
        model.model = Mock(side_effect=[
            [SimpleNamespace(keypoints=keypoints, boxes=boxes)],
            [SimpleNamespace(keypoints=keypoints, boxes=None)],
        ])
        processor = Processor(neural_detector=model)
        first = processor.process(frame(), safe=True)
        self.assert_review(first, "multiple_predictions")
        self.assertGreaterEqual(first.bounds[2], 550)
        second = processor.process(frame(), safe=True)
        self.assertEqual(second.status, Status.CROPPED)
        self.assertLess(second.bounds[2], 370)
        self.assertEqual(model.model.call_count, 2)

    def test_sticker_on_cover(self):
        image = frame()
        image[70:410, 80:560] = 145
        image[140:250, 300:460] = 245
        result = self.proposal(image, rectangle(300, 140, 460, 250))
        self.assert_review(result, "detector_disagreement")
        self.assertLessEqual(result.bounds[0], 80)
        self.assertGreaterEqual(result.bounds[2], 560)

    def test_ink_outside_even_when_paper_agrees(self):
        image = frame()
        for y in range(150, 280, 6):
            image[y:y+2, 400:480] = 0
        result = self.proposal(image, rectangle(100, 90, 300, 390))
        self.assert_review(result, "possible_text_outside")
        self.assertGreaterEqual(result.bounds[2], 480)

    def test_protect_edge_even_with_matching_detectors(self):
        image = frame()
        image[:100, 100:300] = 220
        result = self.proposal(image, rectangle(100, 0, 300, 390))
        self.assert_review(result, "frame_edge")
        self.assertEqual(result.bounds[1], 0)

    def test_margin_depends_on_side_and_preserves_owned_array(self):
        image = frame()
        image[90:390, 300:321] = 220
        result = self.proposal(image, rectangle(100, 90, 300, 390))
        self.assertEqual(result.status, Status.CROPPED)
        self.assertGreater(result.bounds[2], 321)
        self.assertFalse(np.shares_memory(result.image, image))
        x, y, u, v = result.bounds
        np.testing.assert_array_equal(result.image, image[y:v, x:u])

    def test_no_independent_paper_region_proposes_full_frame(self):
        image = np.full((480, 640, 3), 225, np.uint8)
        image[40:430, 50:590] = 45
        image[140:250, 300:460] = 150
        result = self.proposal(image, rectangle(300, 140, 460, 250))
        self.assert_review(result, "uncertain_background")
        self.assertEqual(result.bounds, (0, 0, 640, 480))

    def test_missing_and_failed_detections(self):
        image = frame()
        processor = Processor()
        with patch.object(processor, "detect", return_value=Detection(None)):
            result = processor.process(image, safe=True)
            self.assert_review(result, "missing_document")
            self.assertEqual(result.bounds, (0, 0, 640, 480))
        model = detector(None)
        model.detect_document.side_effect = RuntimeError("failed")
        result = Processor(neural_detector=model).process(image, safe=True)
        self.assert_review(result, "unreliable_prediction")


class ReviewTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / "input"
        self.output = root / "output"
        self.source.mkdir()
        image = frame()
        image[85:395, 350:545] = 190
        for name in ("a.png", "b.png", "c.png"):
            self.assertTrue(cv2.imwrite(str(self.source / name), image))
        self.processor = CalibratedImageProcessor(ProcessingConfig(), None)
        self.processor.neural_detector = detector(rectangle(100, 90, 300, 390))
        self.manager = ManualCropManager(ManualCropConfig())

    def load(self):
        events = []
        stats = self.processor.process_folder(self.source, self.output,
                                              progress_callback=lambda i, *_: events.append(i))
        self.assertEqual(events, [1, 2, 3])
        self.assertEqual((stats["processed"], stats["needs_review"], stats["failed"]), (0, 3, 0))
        self.assertFalse(self.output.exists())
        self.manager.load_review(json.loads(json.dumps(stats["review"])))
        self.manager.get_next_image()

    def test_confirmation_advances_once_and_never_reinfers(self):
        self.load()
        m = self.manager
        with patch.object(m, "_record_sample", side_effect=AssertionError) as record:
            self.assertEqual(m.current_points, m.get_suggested_points())
            m.set_points(rectangle(10, 20, 109, 219).tolist())
            self.assertTrue(m.save_crop(self.output / "a.png"))
            self.assertEqual(cv2.imread(str(self.output / "a.png")).shape, (200, 100, 3))
            self.assertEqual(m.get_next_image()[1], "b.png")
            self.assertIsNone(m.get_previous_image())
            m.skip_current_image()
            self.assertEqual(m.get_next_image()[1], "c.png")
            self.assertTrue(m.save_full_frame(self.output / "c.png"))
            self.assertEqual((self.output / "c.png").read_bytes(), (self.source / "c.png").read_bytes())
            self.assertEqual(m.get_next_image()[1], "b.png")
            self.assertTrue(m.save_full_frame(self.output / "b.png"))
            self.assertIsNone(m.get_next_image())
            self.assertIsNone(m.get_previous_image())
            record.assert_not_called()
        self.assertEqual(self.processor.neural_detector.detect_document.call_count, 3)

    def test_failed_confirmation_does_not_consume_item(self):
        self.load()
        m = self.manager
        original = m.current_path
        self.assertFalse(m.save_full_frame(original, overwrite=True))
        self.assertEqual(m.current_path, original)
        self.assertFalse(m.saved_indices)
        self.assertTrue(m.save_crop(self.output / "a.png"))
        m.get_next_image()
        self.assertFalse(m.save_full_frame(self.output / "a.png"))
        self.assertEqual(m.current_path.name, "b.png")

    def test_changed_dimensions_reject_stale_proposal(self):
        self.load()
        m = self.manager
        self.assertTrue(cv2.imwrite(str(self.source / "b.png"), frame()[:200]))
        m.skip_current_image()
        self.assertEqual(m.get_next_image()[1], "c.png")
        self.assertIn("b.png", m.read_errors[0])
        self.assertFalse(m.saved_indices)

    def test_review_never_overwrites_existing_derivative(self):
        self.output.mkdir()
        target = self.output / "b.png"
        target.write_bytes(b"keep")
        stats = self.processor.process_folder(self.source, self.output, overwrite=True)
        self.assertEqual(stats["needs_review"], 3)
        self.assertEqual(target.read_bytes(), b"keep")
