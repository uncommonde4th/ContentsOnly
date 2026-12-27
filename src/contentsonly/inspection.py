"""Offline inspection for the models and doctor commands."""
from importlib import metadata, util
import platform
from pathlib import Path

import numpy as np

from .api import Processor
from .exceptions import ModelError
from .results import Status


def _dependency(module: str, distribution: str) -> dict:
    present = util.find_spec(module) is not None
    try:
        version = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        version = None
    return {"present": present, "version": version}


def _verify(model_dir: str | Path | None, key: str) -> None:
    """Check trusted files and exercise the selected detector on a synthetic page."""
    processor = Processor(key, model_dir=model_dir, strict=True)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[100:380, 160:480] = 220
    result = processor.process(image)
    if result.status == Status.FAILED:
        raise ModelError(str(result.diagnostics))


def inspect_models(processor: Processor, *, verify: bool = False) -> dict:
    registry = processor.registry
    dependencies = {name: util.find_spec(name) is not None
                    for name in ("numpy", "cv2", "onnxruntime", "torch", "torchvision", "ultralytics", "PIL")}
    models = []
    for key, spec in registry.manifests.items():
        required = ["numpy", "cv2"]
        if spec.runtime == "onnxruntime":
            required.append("onnxruntime")
        elif spec.files:
            required.extend(("torch", "torchvision", "ultralytics", "PIL"))
        files = {role: path.is_file() for role, path in registry.paths(key).items()}
        missing = [name for name in required if not dependencies[name]]
        entry = {
            "id": key, "name": spec.name, "version": spec.version,
            "architecture": spec.architecture, "runtime": spec.runtime, "devices": spec.devices, "files": files,
            "files_present": all(files.values()), "missing_dependencies": missing,
            "dependencies_present": not missing, "verification": "not_run",
        }
        if verify:
            if files and not any(files.values()):
                entry["verification"] = "not_installed"
            else:
                try:
                    _verify(processor.config.model_dir, key)
                except (OSError, ValueError, ModelError) as exc:
                    entry.update(verification="failed", error=str(exc))
                else:
                    entry["verification"] = "passed"
        models.append(entry)
    return {"model_dir": str(registry.directory), "pose_dir": str(registry.pose_directory),
            "models": models, "manifest_errors": registry.errors}


def doctor(model_dir: Path | None, verify: bool) -> dict:
    """Inspect local packages and CUDA without importing the graphical client."""
    import cv2

    packages = {module: _dependency(module, distribution) for distribution, module in (
        ("numpy", "numpy"), ("opencv-python", "cv2"), ("Pillow", "PIL"),
        ("PySide6-Essentials", "PySide6"), ("tkinter", "tkinter"), ("torch", "torch"), ("torchvision", "torchvision"),
        ("ultralytics", "ultralytics"), ("onnxruntime", "onnxruntime"),
    )}
    packages["cv2"]["version"] = cv2.__version__
    packages["tkinter"]["present"] &= util.find_spec("_tkinter") is not None
    cuda = False
    if packages["torch"]["present"]:
        try:
            import torch
            cuda = torch.cuda.is_available()
        except (ImportError, OSError, RuntimeError) as exc:
            packages["torch"]["error"] = str(exc)
    return {
        "python": platform.python_version(), "os": platform.system(),
        "architecture": platform.machine(), "packages": packages, "cpu": True, "cuda": cuda,
        **inspect_models(Processor(model_dir=model_dir), verify=verify),
    }
