"""Results for one decoded BGR image in source pixel coordinates."""
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
from typing import Optional, Tuple

import numpy as np

from contentsonly.core.geometry import Bounds
from contentsonly.exceptions import WriteError


class Status(str, Enum):
    """Image processing decision, independent of file publication."""

    CROPPED = "cropped"
    NEEDS_REVIEW = "needs_review"
    UNCHANGED = "unchanged"
    NOT_FOUND = "not_found"
    FAILED = "failed"


@dataclass(frozen=True)
class Diagnostic:
    """Machine-readable event with optional detail."""

    code: str
    message: str = ""


@dataclass(frozen=True, eq=False)
class Detection:
    """Primary proposal and optional outlines and mask in decoded coordinates."""

    contour: Optional[np.ndarray]
    method: Optional[str] = None
    diagnostics: Tuple[Diagnostic, ...] = ()
    extra_boxes: Tuple[Tuple[float, float, float, float], ...] = ()
    contours: Tuple[np.ndarray, ...] = ()
    mask: Optional[np.ndarray] = None
    confidence: Optional[float] = None
    model: Optional[str] = None
    version: Optional[str] = None
    device: Optional[str] = None
    runtime: str | None = None


@dataclass(frozen=True, eq=False)
class Result:
    """Owned output pixels or a withheld proposal, plus the original detection."""

    status: Status
    source_size: Tuple[int, int]
    image: Optional[np.ndarray] = None
    bounds: Optional[Bounds] = None
    method: Optional[str] = None
    corners: Optional[np.ndarray] = None
    diagnostics: Tuple[Diagnostic, ...] = ()
    model: Optional[str] = None
    version: Optional[str] = None
    confidence: Optional[float] = None
    device: Optional[str] = None

    detection: Detection | None = None
    source: Path | None = None
    _jpeg_quality: int = field(default=95, repr=False)
    runtime: str | None = None

    @property
    def needs_review(self) -> bool:
        """Whether the proposed bounds require explicit confirmation."""
        return self.status == Status.NEEDS_REVIEW

    @property
    def mask(self) -> np.ndarray | None:
        """Full-resolution binary paper mask when supplied by the detector."""
        return self.detection.mask if self.detection else None

    @property
    def contours(self) -> tuple[np.ndarray, ...]:
        """Source-space polygons in descending area order for paper segmentation."""
        return self.detection.contours if self.detection else ()

    @property
    def fallbacks(self) -> tuple[Diagnostic, ...]:
        """Reasons for switching away from a requested detector."""
        return fallback_events(self.diagnostics)

    @property
    def review_reasons(self) -> tuple[str, ...]:
        """Diagnostic codes for a withheld proposal, excluding model switches."""
        return review_codes(self.status, self.diagnostics)

    def save(self, path: str | Path) -> Path:
        """Publish owned pixels without replacing an existing file."""
        if self.status not in (Status.CROPPED, Status.UNCHANGED) or self.image is None:
            raise WriteError(f"No publishable pixels for {self.status.value}")
        from .io.safe_output import save_result
        return save_result(Path(path), self.image, self.source, self._jpeg_quality)

    def map_to_source(self, x: float, y: float) -> tuple[float, float]:
        """Map a point in a rectangular output back into the decoded input."""
        if self.bounds is None:
            raise ValueError("No output geometry")
        return x + self.bounds[0], y + self.bounds[1]


def fallback_events(notes: tuple[Diagnostic, ...]) -> tuple[Diagnostic, ...]:
    return tuple(n for n in notes if n.code in ("model_unavailable", "model_miss", "inference_error"))


def review_codes(status: Status | None, notes: tuple[Diagnostic, ...]) -> tuple[str, ...]:
    if status != Status.NEEDS_REVIEW:
        return ()
    switches = fallback_events(notes)
    return tuple(n.code for n in notes if n not in switches)


class FileAction(str, Enum):
    """What happened to the output file, independently of the detection."""

    SAVED = "saved"
    NOT_REQUESTED = "not_requested"
    WITHHELD = "withheld"
    SKIPPED = "skipped"
    CONFLICT = "conflict"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class FileRecord:
    """One batch entry without pixel buffers. Status is absent before processing."""

    source: Path
    action: FileAction
    status: Status | None = None
    output: Path | None = None
    source_size: tuple[int, int] | None = None
    bounds: Bounds | None = None
    diagnostics: tuple[Diagnostic, ...] = ()
    model: str | None = None
    version: str | None = None
    device: str | None = None
    confidence: float | None = None
    runtime: str | None = None

    @property
    def review_reasons(self) -> tuple[str, ...]:
        """Return the safety codes for this file."""
        return review_codes(self.status, self.diagnostics)

    @property
    def fallbacks(self) -> tuple[Diagnostic, ...]:
        """Return any detector switches for this file."""
        return fallback_events(self.diagnostics)


@dataclass(frozen=True, slots=True)
class BatchReport:
    """Ordered per-file decisions. No input or output images are retained."""

    items: tuple[FileRecord, ...]

    @property
    def review(self) -> tuple[FileRecord, ...]:
        """Proposals withheld for manual inspection."""
        return tuple(item for item in self.items if item.status == Status.NEEDS_REVIEW)

    @property
    def failed(self) -> int:
        """Count read, processing and publication errors."""
        return sum(item.action == FileAction.FAILED for item in self.items)

    @property
    def saved(self) -> int:
        """Count files successfully published."""
        return sum(item.action == FileAction.SAVED for item in self.items)
