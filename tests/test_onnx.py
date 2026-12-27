"""Portable graph contract tests without downloaded models or ML dependencies."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contentsonly import ModelError, Processor
from contentsonly.detectors.onnx_paper import OnnxPaperDetector
from contentsonly.detectors.paper import prepare
from contentsonly.detectors.registry import BUILTINS, Registry
from contentsonly.inspection import inspect_models
from contentsonly.reports import item_data


class OnnxTests(unittest.TestCase):
    def test_mask_matches_float_threshold(self):
        import cv2
        from contentsonly.detectors.paper import finish

        prob = np.random.default_rng(42).random((384, 384), dtype=np.float32)
        prob[10:30, 20:40] = 0.5
        for width, height in ((317, 501), (1, 1), (1, 4), (3, 1), (1024, 800)):
            expected = np.uint8(cv2.resize(prob, (width, height)) >= .5) * 255
            result = finish(prob, (0, 0, 384, 384, width, height))
            np.testing.assert_array_equal(result.mask, expected)

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = np.zeros((120, 240, 3), np.uint8)
        self.image[20:100, 30:210] = 220
        self.graph = self.home / "sample.onnx"
        self.graph.write_bytes(b"verified test bytes")
        self.spec = replace(BUILTINS["seg62-onnx"], name="Example", files={
            "graph": (self.graph.name, hashlib.sha256(self.graph.read_bytes()).hexdigest())})
        (self.home / "custom.json").write_text(json.dumps(asdict(self.spec)), encoding="utf-8")
        self.ort = Mock()
        self.session = self.ort.InferenceSession.return_value
        self.session.get_inputs.return_value = [SimpleNamespace(
            type="tensor(float)", shape=[1, 3, 384, 384], name="pixels")]
        self.session.get_outputs.return_value = [SimpleNamespace(
            type="tensor(float)", shape=[1, 1, 384, 384])]
        self.output = np.zeros((1, 1, 384, 384), np.float32)
        self.output[:, :, 130:250, 50:330] = .9
        self.session.run.return_value = [self.output]
        self.enterContext(patch.dict(sys.modules, {"onnxruntime": self.ort, "torch": None,
                                                   "torchvision": None, "ultralytics": None}))

    def test_padding_and_channels(self):
        self.image[0, 0] = (1, 2, 3)
        data, geometry = prepare(self.image)
        self.assertEqual(geometry, (0, 96, 384, 192, 240, 120))
        self.assertEqual(data.dtype, np.float32)
        np.testing.assert_allclose(data[0, :, 96, 0], np.array([3, 2, 1]) / 255)
        np.testing.assert_allclose(data[0, :, 0, 0], 114 / 255)

    def test_custom_model_lazy_load_and_metadata(self):
        processor = Processor("custom", model_dir=self.home, strict=True)
        self.ort.InferenceSession.assert_not_called()
        for _ in range(2):
            result = processor.process(self.image)
            self.assertEqual((result.model, result.runtime, result.device), ("Example", "onnxruntime", "cpu"))
            self.assertEqual(result.mask.shape, self.image.shape[:2])
            self.assertEqual(len(result.contours), 1)
        self.ort.InferenceSession.assert_called_once()
        args, kwargs = self.ort.InferenceSession.call_args
        self.assertEqual(args[0], self.graph.read_bytes())
        self.assertEqual(kwargs["providers"], ["CPUExecutionProvider"])
        self.assertEqual(self.session.run.call_count, 2)
        self.assertEqual(self.session.run.call_args.args[1]["pixels"].shape, (1, 3, 384, 384))
        with patch.object(processor, "process_file", return_value=result):
            self.assertEqual(item_data(processor.process_item("example.png"))["runtime"], "onnxruntime")

    def test_integrity_and_fallback(self):
        self.graph.write_bytes(b"other")
        with self.assertRaisesRegex(ModelError, "SHA-256"):
            Processor("custom", model_dir=self.home, strict=True).process(self.image)
        result = Processor("custom", model_dir=self.home).process(self.image)
        self.assertEqual(result.runtime, "opencv")
        self.assertEqual(result.fallbacks[0].code, "model_unavailable")
        self.ort.InferenceSession.assert_not_called()

    def test_auto_and_previous_snapshot(self):
        registry = Registry(self.home)
        self.assertEqual(registry.automatic_keys("cpu"), ["seg62", "pose"])
        (self.home / "seg62.onnx").write_bytes(self.graph.read_bytes())
        self.assertEqual(registry.automatic_keys("cpu")[0], "seg62-onnx")
        self.assertEqual(registry.automatic_keys("cuda"), ["seg62", "pose"])
        self.assertEqual(registry.automatic_keys("cpu", snapshot={"seg62": {}, "pose": {}}),
                         ["seg62", "pose"])
        registry.manifests["seg62-onnx"] = replace(self.spec, files={
            "graph": ("seg62.onnx", self.spec.files["graph"][1])})
        self.assertEqual(registry.processor().detect(self.image).runtime, "onnxruntime")

    def test_wrong_extension_or_device(self):
        with self.assertRaises(ValueError):
            Registry(self.home).register("bad", replace(self.spec, files={"graph": ("bad.pt", "0"*64)}))
        with self.assertRaisesRegex(ModelError, "Unsupported device"):
            Processor("custom", model_dir=self.home, device="cuda", strict=True).process(self.image)

    def test_missing_runtime(self):
        with patch.dict(sys.modules, {"onnxruntime": None}):
            with self.assertRaises(ModelError):
                Processor("custom", model_dir=self.home, strict=True).process(self.image)
        with patch("contentsonly.inspection.util.find_spec", side_effect=lambda n: None if n == "onnxruntime" else True):
            info = inspect_models(Processor(model_dir=self.home))
        record = next(m for m in info["models"] if m["id"] == "custom")
        self.assertEqual(record["missing_dependencies"], ["onnxruntime"])

    def test_invalid_shapes_and_probabilities(self):
        self.session.get_inputs.return_value[0].shape[2] = 320
        with self.assertRaises(ValueError):
            OnnxPaperDetector(b"wrong shape")
        self.session.get_inputs.return_value[0].shape[2] = 384
        self.output[0, 0, 100, 100] = np.nan
        with self.assertRaisesRegex(ModelError, "probabilities"):
            Processor("custom", model_dir=self.home, strict=True).process(self.image)
