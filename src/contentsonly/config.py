"""Validated, immutable processing options."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Literal

from .exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class Calibration:
    """Numeric inputs used by the classical detector, in BGR order."""

    avg_color: tuple | None = None
    avg_bg_color: tuple | None = None
    document_color_std: tuple | None = None
    bg_samples: tuple = ()
    color_threshold: float = 0
    edge_threshold: float = 0
    area_range: tuple = (0, 0)
    aspect_ratio_range: tuple = (0, 0)

    def __post_init__(self):
        def number(value):
            if type(value) not in (int, float) or not 0 <= value <= 1e15 or not math.isfinite(value):
                raise ConfigurationError("Invalid calibration value")
            return value

        def vector(values, size):
            if not isinstance(values, (tuple, list)) or len(values) != size:
                raise ConfigurationError("Invalid calibration vector")
            data = tuple(map(number, values))
            if (size == 3 and max(data) > 255) or (size == 2 and data[0] > data[1]):
                raise ConfigurationError("Invalid calibration range")
            return data

        for key, value in asdict(self).items():
            if key == "bg_samples":
                if not isinstance(value, (tuple, list)):
                    raise ConfigurationError("Expected background samples")
                value = tuple(vector(sample, 3) for sample in value)
            elif key.endswith("_range"):
                value = vector(value, 2)
            elif key.endswith("_threshold"):
                number(value)
            elif value is not None:
                value = vector(value, 3)
            object.__setattr__(self, key, value)

    @classmethod
    def capture(cls, config):
        """Freeze only the statistics used during detection."""
        import json
        data = {key: getattr(config, key) for key in asdict(cls())}
        return cls(**json.loads(json.dumps(data, default=lambda x: x.tolist())))

    def apply(self, config):
        import numpy as np
        for key, value in asdict(self).items():
            if value is not None and key in ("avg_color", "avg_bg_color", "document_color_std", "bg_samples"):
                value = np.asarray(value, dtype=np.float32)
            setattr(config, key, value)


@dataclass(frozen=True, slots=True)
class ProcessorConfig:
    """Options for one sequential processing session."""

    model: str = "auto"
    device: Literal["cpu", "cuda"] = "cpu"
    model_dir: str | Path | None = None
    strict: bool = False
    safe: bool = True
    jpeg_quality: int = 95
    calibration: Calibration | None = None
    pose_dir: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.calibration, dict):
            try:
                object.__setattr__(self, "calibration", Calibration(**self.calibration))
            except TypeError as exc:
                raise ConfigurationError(str(exc)) from exc
        if self.calibration is not None and not isinstance(self.calibration, Calibration):
            raise ConfigurationError("Expected calibration settings")
        if not isinstance(self.model, str) or not self.model:
            raise ConfigurationError("Expected a non-empty model ID")
        if self.device not in ("cpu", "cuda"):
            raise ConfigurationError("Expected cpu or cuda")
        if self.model_dir is not None and not isinstance(self.model_dir, (str, Path)):
            raise ConfigurationError("Expected a model directory path")
        if self.pose_dir is not None and not isinstance(self.pose_dir, str):
            raise ConfigurationError("Expected a pose directory path")
        if not isinstance(self.strict, bool) or not isinstance(self.safe, bool):
            raise ConfigurationError("strict and safe must be booleans")
        if self.strict and self.model == "auto":
            raise ConfigurationError("Strict selection requires an explicit model ID")
        if self.model == "heuristics" and self.device != "cpu":
            raise ConfigurationError("Heuristics require CPU")
        if type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100:
            raise ConfigurationError("Expected JPEG quality in 1..100")
