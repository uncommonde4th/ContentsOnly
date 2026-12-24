"""Results for one decoded BGR image in source pixel coordinates."""
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import numpy as np

from .geometry import Bounds


class Status(str, Enum):
    CROPPED = "cropped"
    NEEDS_REVIEW = "needs_review"
    UNCHANGED = "unchanged"
    NOT_FOUND = "not_found"
    FAILED = "failed"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str = ""


@dataclass(frozen=True, eq=False)
class Detection:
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


@dataclass(frozen=True, eq=False)
class Result:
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

    def map_to_source(self, x, y):
        """Map a point in a rectangular output back into the decoded input."""
        if self.bounds is None:
            raise ValueError("No output geometry")
        return x + self.bounds[0], y + self.bounds[1]
