"""Public contracts checked without external models."""
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import contentsonly as co
from contentsonly.detectors.outlines import paper_detection
from contentsonly.detectors.registry import Registry


class PublicAPI(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.home / "📚 Дело"
        self.source.mkdir()
        self.target = self.home / "Срезы"
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.image[100:380, 160:480] = (220, 210, 200)
        self.p = co.Processor("heuristics", model_dir=self.home)
        self.page = self.source / "ёж.png"
        self.page.write_bytes(cv2.imencode(".png", self.image)[1].tobytes())

    def test_isolated_import_and_logging(self):
        script = """
import sys, logging
from pathlib import Path
sys.path.insert(0, sys.argv[1])
root = logging.getLogger()
before = (root.level, root.handlers.copy())
import contentsonly as co
co.Processor()
assert before == (root.level, root.handlers)
assert not {'torch','ultralytics','PIL','tkinter','contentsonly.gui'} & set(sys.modules)
"""
        subprocess.run([sys.executable, "-I", "-c", script, str(Path(co.__file__).parents[1])],
                       cwd=self.home, check=True, timeout=30)

    def test_memory_only_owned_bgr_and_geometry(self):
        initial = self.image.copy()
        with contextlib.chdir(self.home), patch.object(cv2, "imwrite") as write:
            result = self.p.process(self.image)
            write.assert_not_called()
            self.assertEqual(list(self.home.iterdir()), [self.source])
        self.assertIsInstance(result, co.Result)
        self.assertIsInstance(result.detection, co.Detection)
        self.assertEqual(result.status, co.Status.CROPPED)
        self.assertEqual(result.source_size, (640, 480))
        x, y, u, v = result.bounds
        self.assertEqual(result.map_to_source(2, 4), (x + 2, y + 4))
        np.testing.assert_array_equal(result.image, initial[y:v, x:u])
        result.image[:] = 0
        np.testing.assert_array_equal(self.image, initial)

    def test_invalid_array_and_config(self):
        for image in ([], self.image[:, :, 0], self.image.astype(float), self.image[:0]):
            with self.assertRaises(co.InputError):
                self.p.process(image)
        for kwargs in ({"model": "unknown"}, {"device": "bad"}, {"strict": True},
                       {"jpeg_quality": 110}, {"safe": 0}):
            with self.assertRaises(co.ConfigurationError):
                co.Processor(**kwargs)
        opts = co.ProcessorConfig(model="heuristics", jpeg_quality=82)
        self.assertEqual(co.Processor.from_config(opts).config, opts)

    def test_unicode_no_clobber_and_read_only(self):
        raw = self.page.read_bytes()
        result = self.p.process_file(self.page)
        self.assertEqual(result.source, self.page.resolve())
        target = self.target / self.page.name
        self.assertFalse(target.exists())
        self.assertEqual(result.save(target), target)
        for path in (target, self.page):
            with self.assertRaises(co.OutputConflict):
                result.save(path)
        self.assertEqual(raw, self.page.read_bytes())
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(target.read_bytes(), np.uint8), 1), result.image)
        with self.assertRaises(co.OutputConflict):
            self.p.process_folder(self.source, self.source)

    def test_exif_orientation(self):
        path = self.source / "rotate.jpg"
        photo = Image.fromarray(self.image)
        exif = photo.getexif()
        exif[274] = 6
        photo.save(path, exif=exif)
        self.assertEqual(self.p.process_file(path).source_size, (480, 640))

    def test_missing_and_corrupt_input(self):
        for data in (None, b"", b"bad"):
            path = self.source / "broken.jpg"
            if data is not None:
                path.write_bytes(data)
            with self.assertRaises(co.ReadError):
                self.p.process_file(path)
        with self.assertRaises(co.ReadError):
            self.p.process_folder(self.target)

    def test_reuse_and_single_pass(self):
        adapter = Mock()
        adapter.detect.return_value = paper_detection(self.image[:, :, 0], .96)
        with patch.object(Registry, "_load", return_value=adapter) as load:
            processor = co.Processor("seg62", strict=True)
            for _ in range(3):
                result = processor.process_file(self.page)
                self.assertEqual((result.model, result.version, result.device), ("Seg62", "62", "cpu"))
                self.assertEqual(len(result.contours), 1)
                self.assertIs(result.mask, result.detection.mask)
            load.assert_called_once()
            self.assertEqual(adapter.detect.call_count, 3)

    def test_default_review_cannot_save(self):
        adapter = Mock()
        adapter.detect.return_value = paper_detection(np.zeros((480, 640), np.uint8))
        with patch.object(Registry, "_load", return_value=adapter):
            p = co.Processor()
            result = p.process(self.image)
            self.assertTrue(result.needs_review)
            self.assertIn("invalid_prediction", result.review_reasons)
            self.assertIsNone(result.image)
            with self.assertRaises(co.WriteError):
                result.save(self.target / "bad.png")
            report = p.process_folder(self.source, self.target)
            self.assertEqual(report.review[0].bounds, result.bounds)
            self.assertEqual(report.review[0].action, co.FileAction.WITHHELD)
            self.assertFalse(self.target.exists())

    def test_strict_and_fallback(self):
        with self.assertRaises(co.ModelError):
            co.Processor("seg62", model_dir=self.home, strict=True).process(self.image)
        result = co.Processor(model_dir=self.home).process(self.image)
        self.assertEqual(result.model, "heuristics")
        self.assertEqual([x.code for x in result.fallbacks], ["model_unavailable"] * 2)
        with patch.object(Registry, "_load") as load:
            p = co.Processor("pose", strict=True, safe=False)
            load.return_value.detect.return_value = co.Detection(None)
            self.assertEqual(p.process(self.image).status, co.Status.NOT_FOUND)
            load.return_value.detect.side_effect = RuntimeError("unavailable device")
            with self.assertRaises(co.ModelError):
                p.process_folder(self.source)

    def test_model_paths_are_not_ambient(self):
        explicit = self.home / "dedicated"
        env = self.home / "env"
        user = self.home / ".contentsonly" / "models"
        user.mkdir(parents=True)
        settings = {"HOME": str(self.home), "USERPROFILE": str(self.home),
                    "CONTENTSONLY_MODEL_DIR": str(env)}
        with contextlib.chdir(self.home), patch.dict(os.environ, settings):
            self.assertEqual(Path.home(), self.home)
            (self.home / "doc_detector.pt").write_bytes(b"bad")
            self.assertEqual(Registry(explicit).directory, explicit.resolve())
            self.assertEqual(Registry().directory, env)
            del os.environ["CONTENTSONLY_MODEL_DIR"]
            self.assertEqual(Registry().directory, user)
            self.assertEqual(set(co.Processor().available_detectors()), {"heuristics"})

    def test_batch_progress_conflicts_and_continuation(self):
        (self.source / "a.jpg").write_bytes(b"bad")
        (self.source / "b.png").write_bytes(self.page.read_bytes())
        self.target.mkdir()
        (self.target / "b.png").write_bytes(b"keep")
        events = []
        report = self.p.process_folder(self.source, self.target, progress=lambda *args: events.append(args))
        self.assertEqual([i.action for i in report.items],
                         [co.FileAction.FAILED, co.FileAction.CONFLICT, co.FileAction.SAVED])
        self.assertEqual((report.saved, report.failed), (1, 1))
        self.assertEqual((self.target / "b.png").read_bytes(), b"keep")
        self.assertEqual(events[-1], (3, 3, self.page))
        self.assertTrue(all(not hasattr(entry, "image") for entry in report.items))
        self.assertEqual(self.p.process_folder(self.source).items[-1].action, co.FileAction.NOT_REQUESTED)

    def test_write_failure_preserves_diagnostics(self):
        with patch("contentsonly.io.safe_output.save_image", side_effect=OSError("disk full")):
            report = self.p.process_folder(self.source, self.target)
        item = report.items[0]
        self.assertEqual((item.status, item.action), (co.Status.CROPPED, co.FileAction.FAILED))
        self.assertIn("disk full", item.diagnostics[-1].message)
        self.assertFalse(self.target.exists())
