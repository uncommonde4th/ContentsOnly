"""Validated, immutable processing options."""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class ProcessorConfig:
    """Options for one sequential processing session."""

    model: str = "auto"
    device: Literal["cpu", "cuda"] = "cpu"
    model_dir: str | Path | None = None
    strict: bool = False
    safe: bool = True
    jpeg_quality: int = 95

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model:
            raise ConfigurationError("Expected a non-empty model ID")
        if self.device not in ("cpu", "cuda"):
            raise ConfigurationError("Expected cpu or cuda")
        if self.model_dir is not None and not isinstance(self.model_dir, (str, Path)):
            raise ConfigurationError("Expected a model directory path")
        if not isinstance(self.strict, bool) or not isinstance(self.safe, bool):
            raise ConfigurationError("strict and safe must be booleans")
        if self.strict and self.model == "auto":
            raise ConfigurationError("Strict selection requires an explicit model ID")
        if self.model == "heuristics" and self.device != "cpu":
            raise ConfigurationError("Heuristics require CPU")
        if type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100:
            raise ConfigurationError("Expected JPEG quality in 1..100")
