"""Array processing only. No path lookup, file access, Tk or model imports."""
from dataclasses import replace
from typing import Optional

import numpy as np

from contentsonly.core import geometry
from contentsonly.detectors.adapters import ClassicalDetector, Detector, LegacyAdapter
from contentsonly.core.safety import protect
from contentsonly.core.heuristics import Heuristics
from contentsonly.core.profile import CalibrationConfig
from contentsonly.exceptions import ModelError
from contentsonly.results import Detection, Diagnostic, Result, Status


class Processor(Heuristics):
    """Process uint8 BGR arrays. Optional detector instances are owned by the caller."""

    def __init__(self, calibration_config=None, neural_detector=None, *, detector: Optional[Detector] = None):
        super().__init__(calibration_config if calibration_config is not None else CalibrationConfig())
        self.neural_detector = neural_detector
        self.classical = ClassicalDetector(self)
        self.detector = detector if detector is not None else self.classical

    def _get_detector(self):
        if self.neural_detector is not None:
            return LegacyAdapter(self.neural_detector, ClassicalDetector(self))
        return self.detector

    def detect(self, image: np.ndarray) -> Detection:
        detector = self._get_detector()
        if detector is None:
            detector = self.classical
        return detector.detect(image)

    def find_document_auto(self, image, *, details=False):
        detection = self.detect(image)
        return detection if details else detection.contour

    def process(self, image: np.ndarray, *, safe=False) -> Result:
        """Return owned pixels and half-open bounds. Bad input raises.

        Use safe=True for archival processing. NEEDS_REVIEW carries a proposed
        rectangle and diagnostics but no output pixels. Corners always describe
        the primary detection. The default retains the original array API.
        """
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Expected uint8 ndarray")
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Expected non-empty H x W x 3 BGR image")
        try:
            return self._process_detection(image, self.detect(image), safe=safe, copy=True)
        except ModelError:
            raise
        except Exception as exc:
            return Result(Status.FAILED, (image.shape[1], image.shape[0]),
                          diagnostics=(Diagnostic("processing_error", f"{type(exc).__name__}: {exc}"),))

    def _process_detection(self, image, detection, *, safe, copy):
        result = self._crop(image, detection, copy=copy and not safe)
        result = replace(result, model=detection.model, version=detection.version,
                         confidence=detection.confidence, device=detection.device,
                         detection=detection, runtime=detection.runtime)
        if safe:
            return protect(image, result, copy=copy, extra_boxes=detection.extra_boxes)
        return result

    @staticmethod
    def _crop(image, detection, *, copy):
        h, w = image.shape[:2]
        size = (w, h)
        notes = detection.diagnostics
        if detection.contour is None:
            return Result(Status.NOT_FOUND, size, diagnostics=notes + (Diagnostic("no_contour"),))
        pts = detection.contour.reshape(4, 2)
        minimum = min(h, w) * 0.05
        # Polygon adapters already validate their outlines. The rectangle is
        # their union envelope, not a prediction of four independent points.
        if not detection.contours and any(
            np.linalg.norm(pts[i] - pts[j]) < minimum
            for i in range(4) for j in range(i + 1, 4)
        ):
            return Result(Status.NOT_FOUND, size, method=detection.method,
                          diagnostics=notes + (Diagnostic("points_too_close"),))
        bounds = geometry.crop_bounds(image.shape, pts)
        x0, y0, x1, y1 = bounds
        output = image[y0:y1, x0:x1]
        status = Status.CROPPED
        if output.shape[:2] == (h, w):
            status = Status.UNCHANGED
            if not detection.contours:
                notes += (Diagnostic("full_frame"),)
        return Result(status, size, output.copy() if copy else output, bounds,
                      detection.method, pts.copy(), notes)
