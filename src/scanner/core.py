"""Array processing only. No path lookup, file access, Tk or model imports."""
from typing import Tuple

import cv2
import numpy as np

from . import geometry
from .heuristics import Heuristics
from .profile import CalibrationConfig
from .results import Detection, Diagnostic, Result, Status


class Processor(Heuristics):
    """Process uint8 BGR arrays. Optional detector instances are owned by the caller."""

    def __init__(self, calibration_config=None, neural_detector=None):
        super().__init__(calibration_config if calibration_config is not None else CalibrationConfig())
        self.neural_detector = neural_detector

    def _get_detector(self):
        return self.neural_detector

    def detect(self, image: np.ndarray) -> Detection:
        detector = self._get_detector()
        notes = []
        if detector is not None and detector.is_available:
            for threshold in (0.7, 0.5, 0.3, 0.2, 0.1):
                try:
                    points = detector.detect_document(image, conf_threshold=threshold)
                except Exception as exc:
                    notes.append(Diagnostic("inference_error", str(exc)))
                    break
                if points is None:
                    error = getattr(detector, "last_error", None)
                    if isinstance(error, str) and error:
                        notes.append(Diagnostic("inference_error", error))
                        break
                    continue
                # A missing corner cannot safely be inferred from edge midpoints.
                points = np.asarray(points)
                valid, reason = self._validate_points(points, image.shape)
                if valid:
                    method = getattr(detector, "last_method", None)
                    if method not in ("pose", "bbox"):
                        method = "neural"
                    return Detection(points.reshape(-1, 1, 2), method, tuple(notes))
                notes.append(Diagnostic("invalid_prediction", reason))
            notes.append(Diagnostic("neural_miss"))
        elif detector is not None:
            notes.append(Diagnostic("neural_unavailable", getattr(detector, "last_error", None) or ""))

        for method, find in (
            ("light_on_dark", self._find_light_on_dark),
            ("document_edges", self._find_document_edges),
            ("edges", self._find_by_edges),
            ("color", self._find_by_color),
            ("texture", self._find_by_texture),
            # _find_by_edges already tests the relaxed 0.5/1.5 median candidate.
            ("large_rectangle", self._find_any_large_rectangle),
        ):
            contour = find(image)
            if contour is not None:
                return Detection(contour, method, tuple(notes))
        return Detection(None, diagnostics=tuple(notes))

    def find_document_auto(self, image):
        return self.detect(image).contour

    def process(self, image: np.ndarray) -> Result:
        """Return owned pixels, (width, height) and half-open bounds. Bad input raises."""
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Expected uint8 ndarray")
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Expected non-empty H x W x 3 BGR image")
        try:
            return self._crop(image, self.detect(image), copy=True)
        except Exception as exc:
            return Result(Status.FAILED, (image.shape[1], image.shape[0]),
                          diagnostics=(Diagnostic("processing_error", f"{type(exc).__name__}: {exc}"),))

    @staticmethod
    def _crop(image, detection, *, copy):
        h, w = image.shape[:2]
        size = (w, h)
        notes = detection.diagnostics
        if detection.contour is None:
            return Result(Status.NOT_FOUND, size, diagnostics=notes + (Diagnostic("no_contour"),))
        pts = detection.contour.reshape(4, 2)
        minimum = min(h, w) * 0.05
        if any(np.linalg.norm(pts[i] - pts[j]) < minimum
               for i in range(4) for j in range(i + 1, 4)):
            return Result(Status.NOT_FOUND, size, method=detection.method,
                          diagnostics=notes + (Diagnostic("points_too_close"),))
        bounds = geometry.crop_bounds(image.shape, pts)
        x0, y0, x1, y1 = bounds
        output = image[y0:y1, x0:x1]
        status = Status.CROPPED
        if output.shape[:2] == (h, w):
            status = Status.UNCHANGED
            notes += (Diagnostic("full_frame"),)
        return Result(status, size, output.copy() if copy else output, bounds,
                      detection.method, pts.copy(), notes)

    def _validate_points(self, points: np.ndarray, image_shape: Tuple[int, int]) -> Tuple[bool, str]:
        """
        Проверяет валидность предсказанных точек
        Возвращает (валидность, причина невалидности)
        """
        h, w = image_shape[:2]

        if points.shape != (4, 2) or points.dtype.kind not in "iuf" or not np.isfinite(points).all():
            return False, "Expected four finite (x, y) corners"
        points = points.astype(np.float64, copy=False)

        # Проверка 2: Точки не должны быть слишком близко
        min_distance = min(h, w) * 0.05  # 5% от минимальной стороны
        for i in range(4):
            for j in range(i + 1, 4):
                dist = np.linalg.norm(points[i] - points[j])
                if dist < min_distance:
                    return False, f"Точки {i+1} и {j+1} слишком близко ({dist:.0f}px < {min_distance:.0f}px)"

        # Проверка 3: Все точки должны быть в пределах изображения с небольшим запасом
        margin = 50  # небольшой запас для точек на границе
        for i, (x, y) in enumerate(points):
            if x < -margin or x >= w + margin or y < -margin or y >= h + margin:
                return False, f"Точка {i+1} за пределами изображения ({x:.0f}, {y:.0f})"

        # Проверка 4: Площадь контура должна быть разумной
        contour = points.astype(np.float32)
        if not cv2.isContourConvex(contour):
            return False, "Expected a convex quadrilateral"
        area = cv2.contourArea(contour)
        image_area = w * h
        area_ratio = area / image_area

        if area_ratio < 0.01:  # Меньше 1% изображения
            return False, f"Слишком маленькая площадь ({area_ratio*100:.1f}% изображения)"

        if area_ratio > 0.95:  # Больше 95% изображения
            return False, f"Слишком большая площадь ({area_ratio*100:.1f}% изображения)"

        # Все проверки пройдены
        return True, "OK"
