"""Run with python -m unittest discover -s tests. No display or model required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import cv2
except ModuleNotFoundError as exc:
    if exc.name != "cv2":
        raise
    print("OpenCV unavailable: using Pillow test double for image I/O", file=sys.stderr)

    def read(path):
        try:
            with Image.open(path) as image:
                return np.array(image.convert("RGB"))[:, :, ::-1].copy()
        except OSError:
            return None

    def write(path, image, params):
        Image.fromarray(image[:, :, ::-1]).save(path)
        return True

    cv2 = SimpleNamespace(imread=read, imwrite=write, IMWRITE_JPEG_QUALITY=1)

with patch.dict(sys.modules, cv2=cv2):
    import app
    from scanner.calibration import CalibrationConfig, CalibrationManager
    from scanner.image_processor import CalibratedImageProcessor, ProcessingConfig
    from scanner.manual_crop import ManualCropManager, ManualCropConfig
    from tools import label_images
    from tools.label_images import DataLabelingTool


def var(value):
    return SimpleNamespace(get=lambda: value)


POINTS = [(20, 20), (70, 20), (70, 70), (20, 70)]


class Cases(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name) / "in"
        self.out = self.src.parent / "out"
        self.src.mkdir()
        self.out.mkdir()
        self.p = CalibratedImageProcessor.__new__(CalibratedImageProcessor)
        self.p.processing_config = ProcessingConfig()
        self.p.calibration_config = CalibrationConfig()
        self.p.find_document_auto = Mock(return_value=np.array(POINTS))
        self.p._find_any_large_rectangle = Mock(return_value=None)
        self.m = ManualCropManager(ManualCropConfig())
        self.a = app.DocumentScannerApp.__new__(app.DocumentScannerApp)
        self.a.manual_crop_manager = self.m
        self.a.manual_crop_input_var = var(str(self.src))
        self.a.manual_crop_output_var = var(str(self.out))
        self.a.manual_crop_overwrite_var = var(False)
        self.a.manual_crop_compression_var = self.a.process_compression_var = var(85)
        self.a.hint_enabled_var = var(False)
        self.a.manual_crop_status_var = Mock()
        self.a.display_manual_crop_image = Mock()
        self.a.current_manual_crop_image = None
        self.a.manual_crop_canvas = Mock()
        self.dialog = self.enterContext(patch.object(app, "messagebox"))

    def photo(self, name="a.jpg", value=50):
        path = self.src / name
        Image.new("RGB", (100, 100), (value,) * 3).save(path)
        return path

    def batch(self, **kw):
        return self.p.process_folder(self.src, self.out, **kw)


class Batch(Cases):
    def test_rectangular(self):
        image = np.arange(10000).reshape(100, 100)
        result = self.p.rectangular_crop(image, np.array(POINTS))
        np.testing.assert_array_equal(result, image[5:85, 5:85])

    def test_clipped(self):
        image = np.zeros((100, 100, 3))
        points = np.array([[0, 0], [99, 0], [99, 99], [0, 99]])
        self.assertEqual(self.p.rectangular_crop(image, points).shape, image.shape)

    def test_original(self):
        src = self.photo()
        before = src.read_bytes()
        stats = self.p.process_folder(self.src, self.src, overwrite=True)
        self.assertEqual(src.read_bytes(), before)
        self.assertEqual(stats["processed"], 0)

    def test_link(self):
        src = self.photo()
        before = src.read_bytes()
        (self.out / src.name).hardlink_to(src)
        self.assertEqual(self.batch(overwrite=True)["processed"], 0)
        self.assertEqual(src.read_bytes(), before)

    def test_existing(self):
        dest = self.out / self.photo().name
        dest.write_bytes(b"keep")
        self.assertEqual(self.batch()["skipped"], 1)
        self.assertEqual(dest.read_bytes(), b"keep")

    def test_false(self):
        self.photo()
        with patch.object(cv2, "imwrite", return_value=False):
            stats = self.batch()
        self.assertEqual(stats["failed"], 1)
        self.assertTrue(stats["issues"])
        self.assertFalse(list(self.out.iterdir()))

    def test_miss(self):
        self.photo()
        self.p.find_document_auto.return_value = None
        self.assertEqual(self.batch()["skipped"], 1)
        self.assertFalse(list(self.out.iterdir()))

    def test_exception(self):
        self.photo()
        self.p.find_document_auto.side_effect = ValueError("detector failure")
        stats = self.batch()
        self.assertEqual(stats["failed"], 1)
        self.assertIn("detector failure", str(stats["issues"]))
        self.assertFalse(list(self.out.iterdir()))

    def test_continue(self):
        self.photo()
        self.photo("b.jpg")
        self.p.find_document_auto.side_effect = [OSError("bad"), np.array(POINTS)]
        events = []
        stats = self.batch(progress_callback=lambda *args: events.append(len(list(self.out.iterdir()))))
        self.assertEqual((stats["failed"], stats["processed"]), (1, 1))
        self.assertEqual(events, [0, 1])

    def test_copy_name(self):
        src = self.photo("Архив__01.jpeg")
        self.a.copy_images_without_cropping(self.src, self.out)
        self.assertTrue((self.out / src.name).exists())

    def test_copy_false(self):
        self.photo()
        with patch.object(cv2, "imwrite", return_value=False):
            stats = self.a.copy_images_without_cropping(self.src, self.out)
        self.assertEqual(stats["failed"], 1)


class Manual(Cases):
    def test_first(self):
        self.photo()
        self.photo("b.jpg", 200)
        self.a.load_manual_crop_images()
        self.assertEqual(self.m.current_index, 0)
        self.m.set_points(POINTS)
        self.a.save_manual_crop()
        self.assertEqual(self.m.current_index, 1)
        self.assertEqual(int(cv2.imread(str(self.out / "a.jpg"))[0, 0, 0]), 50)

    def test_single_unicode(self):
        src = self.photo("Архив__01.JPEG")
        self.a.load_manual_crop_images()
        self.m.set_points(POINTS)
        self.a.save_manual_crop()
        self.assertTrue((self.out / src.name).exists())
        self.assertIsNone(self.m.current_image)

    def test_write_failure(self):
        self.photo()
        self.m.load_images_from_folder(self.src)
        self.m.get_next_image()
        self.m.set_points(POINTS)
        with patch.object(cv2, "imwrite", return_value=False):
            self.assertFalse(self.m.save_crop(self.out / "a.jpg"))
        self.assertFalse(self.m.saved_indices)
        self.assertEqual(self.m.config.samples_count, 0)
        self.assertEqual(self.m.current_points, POINTS)

    def test_previous_corrupt(self):
        self.photo().write_bytes(b"bad")
        self.photo("b.jpg")
        self.m.load_images_from_folder(self.src)
        self.m.get_next_image()
        self.assertIsNone(self.m.get_previous_image())
        self.assertEqual(self.m.current_index, 1)

    def test_bad_calibration(self):
        c = CalibrationManager(CalibrationConfig())
        c.image_paths = [str(self.photo()), str(self.photo("b.jpg"))]
        Path(c.image_paths[0]).write_bytes(b"bad")
        self.assertEqual(c.get_next_calibration_image()[1], "b.jpg")


class Label(Cases):
    def setUp(self):
        super().setUp()
        self.l = DataLabelingTool.__new__(DataLabelingTool)
        self.l.manual_crop_manager = self.m
        self.l.completed = None
        self.l.annotations_path = self.out
        self.l.images_path = self.out / "images"
        self.l.images_path.mkdir()
        self.l.input_var = var(str(self.src))
        self.photo()
        self.photo("b.jpg")
        self.m.load_images_from_folder(self.src)

    def test_pairs(self):
        (self.out / "a.json").write_text(json.dumps({"imagePath": "a.jpg"}))
        (self.l.images_path / "b.jpg").write_bytes(b"image")
        self.l.filter_unprocessed_images()
        self.assertEqual(len(self.m.image_paths), 2)

    def test_complete_pair(self):
        source = self.src / "a.jpg"
        (self.out / "a.json").write_text(json.dumps({"imagePath": source.name}))
        (self.l.images_path / source.name).write_bytes(source.read_bytes())
        self.l.filter_unprocessed_images()
        self.assertEqual(self.m.image_paths, [str(self.src / "b.jpg")])

    def test_annotation_copy_failure(self):
        self.l.current_image, self.l.current_filename = self.m.get_next_image()
        self.m.set_points(POINTS)
        with patch("shutil.copy2", side_effect=OSError("disk full")), patch.object(label_images, "messagebox"):
            self.assertFalse(self.l.save_annotation())
        self.assertFalse((self.out / "a.json").exists())
        self.assertEqual(self.m.current_path, self.src / "a.jpg")
        self.assertEqual(self.m.current_points, POINTS)

    def test_incomplete_count(self):
        (self.out / "a.json").write_text(json.dumps({"imagePath": "a.jpg"}))
        self.l.total_annotated_var = Mock()
        self.l.update_stats()
        self.assertIn("0", self.l.total_annotated_var.set.call_args.args[0])

    def test_advance(self):
        self.l.current_image, self.l.current_filename = self.m.get_next_image()
        self.m.set_points(POINTS)
        self.assertTrue(self.l.save_annotation())
        self.assertEqual(self.m.get_next_image()[1], "b.jpg")


class EdgeCases(Cases):
    def test_skip_twice_finishes(self):
        self.photo()
        self.m.load_images_from_folder(self.src)
        self.m.get_next_image()
        self.m.skip_current_image()
        self.assertIsNotNone(self.m.get_next_image())
        self.m.skip_current_image()
        self.assertIsNone(self.m.get_next_image())

    def test_previous_then_save(self):
        self.photo()
        self.photo("b.jpg")
        self.a.load_manual_crop_images()
        self.a.next_manual_crop_image()
        self.a.previous_manual_crop_image()
        self.m.set_points(POINTS)
        self.a.save_manual_crop()
        self.assertTrue((self.out / "a.jpg").exists())
        self.assertEqual(self.m.current_path.name, "b.jpg")
        self.assertEqual(self.m.saved_indices, {0})
        self.assertFalse(self.m.skipped_indices)

    def test_manual_original(self):
        src = self.photo()
        before = src.read_bytes()
        self.m.load_images_from_folder(self.src)
        self.m.get_next_image()
        self.m.set_points(POINTS)
        self.assertFalse(self.m.save_crop(src, overwrite=True))
        self.assertEqual(src.read_bytes(), before)
        self.assertEqual(self.m.current_path, src)

    def test_symlink_to_other_input(self):
        self.photo()
        src = self.photo("b.jpg")
        before = src.read_bytes()
        try:
            (self.out / "a.jpg").symlink_to(src)
        except OSError as exc:
            self.skipTest(str(exc))
        self.assertEqual(self.batch(overwrite=True)["failed"], 1)
        self.assertEqual(src.read_bytes(), before)

    def test_partial_write(self):
        dest = self.out / self.photo().name
        dest.write_bytes(b"old")

        def fail(path, *_):
            Path(path).write_bytes(b"partial")
            raise OSError("disk full")

        with patch.object(cv2, "imwrite", side_effect=fail):
            stats = self.batch(overwrite=True)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(dest.read_bytes(), b"old")
        self.assertEqual(list(self.out.iterdir()), [dest])

    def test_calibrated_miss(self):
        self.photo()
        self.p.calibration_config.crop_points = [(x / 100, y / 100) for x, y in POINTS]
        self.p.find_document_auto.return_value = None
        with patch.object(cv2, "imwrite") as writer:
            self.assertEqual(self.batch()["skipped"], 1)
            writer.assert_not_called()

    def test_full_frame_is_not_cropped(self):
        self.photo()
        self.p.find_document_auto.return_value = np.array([[0, 0], [99, 0], [99, 99], [0, 99]])
        stats = self.batch()
        self.assertEqual(stats["processed"], 0)
        self.assertEqual(stats["skipped"], 1)
        self.assertFalse(list(self.out.iterdir()))

    def test_invalid_output(self):
        self.photo()
        self.out.rmdir()
        self.out.write_bytes(b"file")
        self.assertEqual(self.batch()["failed"], 1)

    def test_no_input(self):
        with self.assertRaises(ValueError):
            self.batch()
        self.src.rmdir()
        with self.assertRaises(NotADirectoryError):
            self.batch()
        self.assertFalse(self.src.exists())

    def test_non_jpeg_copy(self):
        src = self.photo("Снимок__01.PnG")
        before = src.read_bytes()
        stats = self.a.copy_images_without_cropping(self.src, self.src, overwrite=True)
        self.assertEqual(stats["processed"], 0)
        self.assertEqual(src.read_bytes(), before)
        self.a.copy_images_without_cropping(self.src, self.out)
        self.assertEqual((self.out / src.name).read_bytes(), before)

    def test_many_corrupt(self):
        self.m.image_paths = ["bad.jpg"] * 1100
        with patch.object(cv2, "imread", return_value=None):
            self.assertIsNone(self.m.get_next_image())
        self.assertEqual(len(self.m.read_errors), 1100)

    def test_existing_created_during_write(self):
        dest = self.out / self.photo().name

        def concurrent(path, *_):
            Path(path).write_bytes(b"ours")
            dest.write_bytes(b"other")
            return True

        with patch.object(cv2, "imwrite", side_effect=concurrent):
            self.assertEqual(self.batch()["skipped"], 1)
        self.assertEqual(dest.read_bytes(), b"other")
