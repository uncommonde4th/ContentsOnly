"""Detector contract and adapters without ML imports."""
from dataclasses import replace
from typing import Protocol, Tuple

import cv2
import numpy as np

from contentsonly.results import Detection, Diagnostic


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> Detection:
        """Return source-space geometry without modifying the BGR input."""
        ...


class ClassicalDetector:
    def __init__(self, methods):
        self.methods = methods

    def detect(self, image):
        for method, find in (
            ("light_on_dark", self.methods._find_light_on_dark),
            ("document_edges", self.methods._find_document_edges),
            ("edges", self.methods._find_by_edges),
            ("color", self.methods._find_by_color),
            ("texture", self.methods._find_by_texture),
            # _find_by_edges already tests the relaxed 0.5/1.5 median candidate.
            ("large_rectangle", self.methods._find_any_large_rectangle),
        ):
            contour = find(image)
            if contour is not None:
                return Detection(contour, method, model="heuristics", version="1", device="cpu")
        return Detection(None, model="heuristics", version="1", device="cpu")


class CornerDetector:
    def __init__(self, backend):
        self.backend = backend

    def detect(self, image: np.ndarray) -> Detection:
        detector = self.backend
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
                    boxes = getattr(detector, "last_regions", ())
                    return Detection(points.reshape(-1, 1, 2), method, tuple(notes),
                                     boxes if isinstance(boxes, tuple) else (),
                                     confidence=getattr(detector, "last_confidence", None))
                notes.append(Diagnostic("invalid_prediction", reason))
            notes.append(Diagnostic("neural_miss"))
        elif detector is not None:
            notes.append(Diagnostic("neural_unavailable", str(getattr(detector, "last_error", None) or "")))

        return Detection(None, diagnostics=tuple(notes))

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


class LegacyAdapter:
    """Compatibility for callers injecting a detect_document backend."""
    def __init__(self, backend, fallback):
        self.primary = CornerDetector(backend)
        self.fallback = fallback

    def detect(self, image):
        result = self.primary.detect(image)
        if result.contour is not None:
            return result
        fallback = self.fallback.detect(image)
        return replace(fallback, diagnostics=result.diagnostics + fallback.diagnostics)
