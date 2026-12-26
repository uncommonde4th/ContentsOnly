"""Local, trusted model manifests. No network discovery or dynamic imports."""
from dataclasses import dataclass, replace
import os
import hashlib
import json
from pathlib import Path
import re
import sys

from contentsonly.core.processor import Processor
from contentsonly.detectors.adapters import CornerDetector
from contentsonly.results import Diagnostic
from contentsonly.exceptions import ConfigurationError, ModelError


def model_paths(directory=None) -> tuple[Path, Path]:
    """Choose one installation at a time. Never combine partial model pairs."""
    if directory is not None:
        folder = Path(directory).expanduser().resolve()
        return folder, folder
    setting = os.environ.get("CONTENTSONLY_MODEL_DIR")
    if setting:
        folder = Path(setting).expanduser()
        if not folder.is_absolute():
            raise ConfigurationError("CONTENTSONLY_MODEL_DIR must be absolute")
        return folder, folder
    user = Path.home() / ".contentsonly" / "models"
    bundled = Path(sys.prefix) / "share" / "contentsonly" / "models"
    if not user.exists() and (bundled / "seg62.onnx").is_file():
        return bundled, bundled
    source = Path(__file__).resolve().parents[2]
    if not user.exists() and source.name == "src" and (source.parent / "pyproject.toml").is_file():
        return source.parent / ".contentsonly-models", source.parent / "models"
    return user, user


@dataclass(frozen=True)
class Manifest:
    name: str
    version: str
    architecture: str
    files: dict
    input: str
    preprocessing: str
    postprocessing: str
    devices: tuple
    origin: str
    license: str

    @property
    def runtime(self) -> str:
        return {"paper-onnx-v1": "onnxruntime", "paper-v1": "torch",
                "yolov8-pose": "ultralytics", "classical": "opencv"}[self.architecture]


BUILTINS = {
    "seg62": Manifest("Seg62", "62", "paper-v1", {
        "encoder": ("pilot44.pt", "d8abff482f7608e61408c7e8c4ca50fc14ca591401c1f32c9ec4b62e6a9f0913"),
        "decoder": ("seg62.pt", "ddfbe0be96c3e1d7f987448bbc31ee287d63ab3bd8401c9c959768187a272b2e"),
    }, "384x384 RGB float32", "INTER_AREA, center pad 114, /255",
        "sigmoid, unpad, bilinear, >=0.5, area >=0.001, epsilon 0.004, union",
        ("cpu", "cuda"), "Local pilot44 encoder and paper decoder", "Unverified, local only"),
    "pose": Manifest("YOLO Pose", "1", "yolov8-pose", {
        "weights": ("doc_detector.pt", "5bbfcb2914c9286510fc55942f647690b38ac45e4d38caa1f38d5c1d785c1664"),
    }, "uint8 BGR, 640 px", "Ultralytics letterbox and normalization",
        "four corners or box, thresholds 0.7/0.5/0.3/0.2/0.1",
        ("cpu", "cuda"), "Original ContentsOnly checkpoint", "Unverified"),
    "heuristics": Manifest("heuristics", "1", "classical", {}, "uint8 BGR", "Calibration optional",
                           "First matching contour", ("cpu",), "ContentsOnly", "Project terms"),
}

BUILTINS["seg62-onnx"] = replace(
    BUILTINS["seg62"], name="Seg62 ONNX", architecture="paper-onnx-v1", devices=("cpu",),
    files={"graph": ("seg62.onnx", "83375e7331341061ba4bb510e043ba92c1c9cc9f9570e90c1036d385bf959073")},
    origin="Local FP32 export of pilot44 and Seg62",
)


class Registry:
    def __init__(self, directory=None, pose_directory=None):
        self.directory, self.pose_directory = model_paths(directory)
        if pose_directory is not None:
            self.pose_directory = Path(pose_directory).resolve()
        self.manifests = {key: replace(m, files=m.files.copy()) for key, m in BUILTINS.items()}
        self.errors = {}
        for path in sorted(self.directory.glob("*.json")):
            try:
                self.register(path.stem, Manifest(**json.loads(path.read_text(encoding="utf-8"))))
            except (TypeError, ValueError, OSError) as exc:
                self.errors[path.name] = str(exc)

    def register(self, key, manifest):
        if key in self.manifests or key == "auto" or not re.fullmatch(r"[a-z0-9_-]+", key):
            raise ValueError("Invalid or duplicate model ID")
        template = next((m for m in BUILTINS.values() if m.architecture == manifest.architecture), None)
        if not template or not template.files:
            raise ValueError("Unknown ML architecture")
        if not all(isinstance(s, str) and s.strip() for s in
                   (manifest.name, manifest.version, manifest.origin, manifest.license)):
            raise ValueError("Incomplete metadata")
        if (not isinstance(manifest.files, dict) or manifest.files.keys() != template.files.keys()
                or not manifest.devices or not set(manifest.devices) <= set(template.devices)
                or any(getattr(manifest, k) != getattr(template, k)
                       for k in ("input", "preprocessing", "postprocessing"))):
            raise ValueError("Incompatible model recipe")
        for entry in manifest.files.values():
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError("Expected filename and SHA-256 pair")
            filename, digest = entry
            suffix = ".onnx" if template.runtime == "onnxruntime" else ".pt"
            if (not re.fullmatch(r"[\w.-]+" + re.escape(suffix), filename)
                    or not re.fullmatch("[a-f0-9]{64}", digest)):
                raise ValueError(f"Expected local {suffix} filename and SHA-256")
        self.manifests[key] = replace(manifest, devices=tuple(manifest.devices))

    def paths(self, key):
        folder = self.pose_directory if key == "pose" else self.directory
        return {role: folder / entry[0] for role, entry in self.manifests[key].files.items()}

    def available(self):
        return [key for key in self.manifests if all(p.is_file() for p in self.paths(key).values())]

    def _checked_bytes(self, key, role, path):
        if not path.is_file():
            raise FileNotFoundError(path.name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.manifests[key].files[role][1]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        return data

    def checked_files(self, key: str) -> dict[str, Path]:
        """Verify the complete installation before invoking a model loader."""
        files = self.paths(key)
        for role, path in files.items():
            self._checked_bytes(key, role, path)
        return files

    def _load(self, key, device):
        manifest = self.manifests[key]
        if device not in manifest.devices:
            raise ValueError(f"Unsupported device {device}")
        if manifest.architecture == "paper-onnx-v1":
            graph = self._checked_bytes(key, "graph", self.paths(key)["graph"])
            from .onnx_paper import OnnxPaperDetector
            return OnnxPaperDetector(graph)
        files = self.checked_files(key)
        if manifest.architecture == "paper-v1":
            from contentsonly.detectors.segmentation import PaperDetector
            return PaperDetector(files, device)
        from contentsonly.detectors.neural_detector import NeuralDocumentDetector
        backend = NeuralDocumentDetector(str(files["weights"]), device)
        if not backend.is_available:
            raise RuntimeError(backend.last_error)
        return CornerDetector(backend)

    def automatic_keys(self, device, *, snapshot=None):
        """Keep existing session chains stable when a graph is installed later."""
        keys = ["seg62", "pose"]
        enabled = ("seg62-onnx" in snapshot if snapshot is not None
                   else self.paths("seg62-onnx")["graph"].is_file())
        if device == "cpu" and enabled:
            keys.insert(0, "seg62-onnx")
        return keys

    def bind(self, processor, model="auto", device="cpu", *, strict=False, snapshot=None):
        """Select a lazy chain, retaining the processor's live calibration."""
        if device not in ("cpu", "cuda"):
            raise ConfigurationError(f"Unknown device {device}")
        if model == "auto":
            keys = self.automatic_keys(device, snapshot=snapshot)
        elif model in self.manifests:
            keys = [] if model == "heuristics" else [model]
        else:
            raise ConfigurationError(f"Unknown model {model}")
        processor.neural_detector = None
        processor.detector = Selection(self, keys, device, processor.classical, strict)
        return processor

    def processor(self, model="auto", device="cpu", calibration_config=None, *, strict=False):
        return self.bind(Processor(calibration_config), model, device, strict=strict)


class Selection:
    def __init__(self, registry, keys, device, classical, strict=False):
        self.strict = strict
        self.registry = registry
        self.keys = keys
        self.device = device
        self.classical = classical
        self.loaded = {}
        self.errors = {}

    def detect(self, image):
        notes = []
        for key in self.keys:
            manifest = self.registry.manifests[key]
            if key not in self.loaded and key not in self.errors:
                try:
                    self.loaded[key] = self.registry._load(key, self.device)
                except Exception as exc:
                    self.errors[key] = Diagnostic("model_unavailable", f"{manifest.name}: {exc}")
            if key in self.errors:
                if self.strict:
                    raise ModelError(self.errors[key].message)
                notes.append(self.errors[key])
                continue
            try:
                result = self.loaded[key].detect(image)
            except Exception as exc:
                if self.strict:
                    raise ModelError(f"{manifest.name}: {exc}") from exc
                notes.append(Diagnostic("inference_error", f"{manifest.name}: {exc}"))
                continue
            notes.extend(result.diagnostics)
            if self.strict and any(note.code == "inference_error" for note in result.diagnostics):
                raise ModelError(f"{manifest.name}: {result.diagnostics[0].message}")
            if not self.strict and result.contour is None and result.mask is None:
                notes.append(Diagnostic("model_miss", manifest.name))
                continue
            return replace(result, model=manifest.name, version=manifest.version,
                           device=self.device, runtime=manifest.runtime, diagnostics=tuple(notes))
        result = self.classical.detect(image)
        return replace(result, runtime="opencv", diagnostics=tuple(notes) + result.diagnostics)
