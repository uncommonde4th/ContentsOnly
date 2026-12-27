"""Sequential, reusable document processing without GUI initialization."""
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .config import Calibration, ProcessorConfig
from .detectors.registry import Manifest, Registry
from .exceptions import InputError, ReadError
from .results import BatchReport, FileRecord, Result


class Processor:
    """Process decoded arrays or files with lazy detectors and safe defaults.

    Reuse one instance sequentially. Concurrent use is unsupported.
    """

    def __init__(self, model: str = "auto", device: Literal["cpu", "cuda"] = "cpu", *,
                 model_dir: str | Path | None = None, strict: bool = False,
                 safe: bool = True, jpeg_quality: int = 95,
                 calibration: Calibration | None = None, pose_dir: str | None = None) -> None:
        self.config = ProcessorConfig(model, device, model_dir, strict, safe, jpeg_quality, calibration, pose_dir)
        self.registry = Registry(model_dir, pose_dir)
        self._engine = self.registry.processor(model, device, strict=strict)
        if self.config.calibration:
            self.config.calibration.apply(self._engine.calibration_config)

    @classmethod
    def from_config(cls, config: ProcessorConfig) -> "Processor":
        """Build a processor from validated session settings."""
        return cls(**asdict(config))

    def available_detectors(self) -> dict[str, Manifest]:
        """List installed manifests by file presence without importing ML libraries."""
        return {key: self.registry.manifests[key] for key in self.registry.available()}

    def process(self, image: np.ndarray) -> Result:
        """Process a nonempty H × W × 3 uint8 BGR array without saving files."""
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[2] != 3 or not image.size):
            raise InputError("Expected a non-empty H x W x 3 uint8 BGR array")
        result = self._engine.process(image, safe=self.config.safe)
        return replace(result, _jpeg_quality=self.config.jpeg_quality)

    def process_file(self, path: str | Path, *, _on_review=None,
                     _decode: Callable[[Path], np.ndarray] | None = None) -> Result:
        """Read an oriented image and return a result without writing it."""
        from .io.files import decode

        try:
            source = Path(path).resolve()
        except OSError as exc:
            raise ReadError(f"Cannot resolve {path}: {exc}") from exc
        image = (_decode or decode)(source)
        result = replace(self.process(image), source=source)
        if _on_review is not None and result.needs_review and result.bounds:
            _on_review(source, result.bounds, image)
        return result

    def process_item(self, source: str | Path, output: str | Path | None = None) -> FileRecord:
        """Analyze one path, optionally publishing a crop to the exact output path."""
        from .io.files import process_entry
        target = Path(output).absolute() if output is not None else None
        return process_entry(Path(source).absolute(), target, self.process_file)

    def process_folder(self, source: str | Path, destination: str | Path | None = None, *,
                       progress: Callable[[int, int, Path], None] | None = None,
                       on_item: Callable[[FileRecord], None] | None = None) -> BatchReport:
        """Process sorted direct children and optionally save accepted crops."""
        from .io.files import process_directory
        folder = Path(destination).absolute() if destination is not None else None
        return process_directory(Path(source).absolute(), folder, self.process_file, progress, on_item)
