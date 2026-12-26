import logging
"""Compatibility API for desktop, file and batch callers."""
from typing import Optional

import cv2
import numpy as np

from contentsonly.io.safe_output import images, run_batch
from contentsonly.core import geometry
from contentsonly.core.processor import Processor
from contentsonly.detectors.neural_detector import NeuralDocumentDetector
from contentsonly.results import Detection
from contentsonly.detectors.registry import Registry


class ProcessingConfig:
    """Простая конфигурация обработки"""
    def __init__(self, model="auto", device="cpu"):
        self.model = model
        self.device = device
        self.jpeg_quality = 95
        self.model_dir = None
        self.strict = False

class CalibratedImageProcessor(Processor):
    """Обработчик изображений с использованием параметров калибровки"""

    def __init__(self, processing_config: ProcessingConfig, calibration_config):
        self.processing_config = processing_config
        super().__init__(calibration_config)
        if processing_config.model is not None:
            Registry(processing_config.model_dir).bind(self, processing_config.model, processing_config.device,
                                                      strict=processing_config.strict)

    def _get_detector(self):
        # Standalone manual sessions created without application settings.
        if self.neural_detector is None and self.processing_config.model is None:
            self.neural_detector = NeuralDocumentDetector()
        return super()._get_detector()

    def crop_with_calibration(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Keep legacy exception propagation and view semantics."""
        detection = Detection(self.find_document_auto(image))
        return self._crop(image, detection, copy=False).image

    rectangular_crop = staticmethod(geometry.rectangular_crop)

    def four_point_transform(self, image: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Выравнивает перспективу по 4 точкам, вычисляя размеры из найденных точек с отступами"""
        # Упорядочиваем точки
        rect = self.order_points(pts)
        (tl, tr, br, bl) = rect

        # ВЫЧИСЛЯЕМ размеры из найденных точек (не используем калибровку для размеров!)
        # Для трапеции берем МАКСИМАЛЬНЫЕ размеры чтобы ничего не обрезать
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))

        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))

        # Валидация: проверяем что размеры разумные (используем калибровку только для валидации)
        if (self.calibration_config.target_size is not None and
            self.calibration_config.target_size[0] > 0 and
            self.calibration_config.target_size[1] > 0):
            target_w, target_h = self.calibration_config.target_size

            # Проверяем что вычисленные размеры не слишком отличаются от калибровочных
            # (допускаем отклонение до 50% в любую сторону)
            aspect_ratio_calc = maxWidth / maxHeight if maxHeight > 0 else 1.0
            aspect_ratio_target = target_w / target_h if target_h > 0 else 1.0

            # Если соотношение сторон сильно отличается, возможно ошибка детекции
            if abs(aspect_ratio_calc - aspect_ratio_target) / aspect_ratio_target > 0.5:
                logging.getLogger(__name__).debug(f"⚠️  Предупреждение: соотношение сторон сильно отличается от калибровки ({aspect_ratio_calc:.2f} vs {aspect_ratio_target:.2f})")

        # Валидация размеров
        if maxWidth < 10 or maxHeight < 10:
            logging.getLogger(__name__).debug("⚠️  Слишком маленький размер, возвращаем оригинал")
            return image

        # Вычисляем отступ (2% от размера или минимум 15 пикселей для гарантии видимости фона)
        # Для длинных документов используем больший отступ
        margin_x, margin_y = geometry.margins(maxWidth, maxHeight)

        # Смещаем исходные точки наружу, чтобы захватить фон вокруг документа
        # Вычисляем центр документа
        center_x = (tl[0] + tr[0] + br[0] + bl[0]) / 4.0
        center_y = (tl[1] + tr[1] + br[1] + bl[1]) / 4.0

        # Вычисляем средние размеры для определения смещения
        avg_width = (widthA + widthB) / 2.0
        avg_height = (heightA + heightB) / 2.0

        # Смещаем каждую точку наружу от центра пропорционально
        expand_factor_x = margin_x / (avg_width / 2.0) if avg_width > 0 else 0.02
        expand_factor_y = margin_y / (avg_height / 2.0) if avg_height > 0 else 0.02

        # Расширяем точки наружу
        expanded_rect = rect.copy()
        for i in range(4):
            dx = rect[i][0] - center_x
            dy = rect[i][1] - center_y
            expanded_rect[i][0] = rect[i][0] + dx * expand_factor_x
            expanded_rect[i][1] = rect[i][1] + dy * expand_factor_y

        # Увеличиваем размеры вывода на отступы
        output_width = maxWidth + 2 * margin_x
        output_height = maxHeight + 2 * margin_y

        logging.getLogger(__name__).debug(f"📐 Вычислены размеры: {maxWidth}x{maxHeight}, выход: {output_width}x{output_height} (отступ {margin_x}x{margin_y})")

        return geometry.warp(image, expanded_rect, output_width, output_height,
                             margin_x, margin_y, border=(255, 255, 255))

    @staticmethod
    def order_points(pts: np.ndarray) -> np.ndarray:
        """Улучшенное упорядочивание точек: top-left, top-right, bottom-right, bottom-left"""
        # Конвертируем в numpy array если нужно
        pts = np.array(pts, dtype=np.float32)

        # Если уже 4x2, используем как есть
        if pts.shape != (4, 2):
            pts = pts.reshape(4, 2)

        rect = geometry.order_points(pts)

        # Валидация: проверяем что точки действительно образуют прямоугольник
        # Вычисляем углы
        def angle_between_points(p1, p2, p3):
            """Вычисляет угол в точке p2"""
            v1 = p1 - p2
            v2 = p3 - p2
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            cos_angle = np.clip(cos_angle, -1, 1)
            return np.arccos(cos_angle) * 180 / np.pi

        # Проверяем углы (должны быть близки к 90 градусам)
        angles = []
        for i in range(4):
            p1 = rect[i]
            p2 = rect[(i + 1) % 4]
            p3 = rect[(i + 2) % 4]
            angles.append(angle_between_points(p1, p2, p3))

        avg_angle = np.mean(angles)
        # Если средний угол сильно отличается от 90, возможно точки перепутаны
        # В этом случае используем альтернативный метод

        if abs(avg_angle - 90) > 30:
            # Альтернативный метод: сортировка по углу от центра
            center = pts.mean(axis=0)
            angles_from_center = []
            for pt in pts:
                angle = np.arctan2(pt[1] - center[1], pt[0] - center[0]) * 180 / np.pi
                angles_from_center.append((angle, pt))

            # Сортируем по углу
            angles_from_center.sort(key=lambda x: x[0])
            sorted_pts = np.array([pt for _, pt in angles_from_center], dtype=np.float32)

            # Находим top-left (наименьшая сумма x+y)
            s = sorted_pts.sum(axis=1)
            top_left_idx = np.argmin(s)

            # Переупорядочиваем начиная с top-left
            rect = np.roll(sorted_pts, -top_left_idx, axis=0)

        return rect

    def process_single_image(self, image_path: str) -> Optional[np.ndarray]:
        """Обрабатывает одно изображение используя калибровку"""
        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Не удалось прочитать изображение: {image_path}")
        return self.process_single_image_from_array(image, image_path)

    def process_single_image_from_array(self, image: np.ndarray, image_path: str = "") -> Optional[np.ndarray]:
        """Return None on a detection miss. Processing exceptions reach the caller."""
        return self.crop_with_calibration(image)

    def process_folder(self, input_folder: str, output_folder: str,
                       calibration_manager=None, progress_callback=None, overwrite=False) -> dict:
        files = images(input_folder, {".jpg", ".jpeg", ".png", ".bmp", ".tiff"})

        def transform(image, path):
            original = self.calibration_config
            try:
                if calibration_manager:
                    profile = calibration_manager.get_best_calibration_for_image(image)
                    if profile is not None:
                        self.calibration_config = profile
                detection = self.find_document_auto(image, details=True)
                # Legacy custom finders can supply a raw contour instead.
                if not isinstance(detection, Detection):
                    detection = Detection(detection)
                return self._process_detection(image, detection, safe=True, copy=False)
            finally:
                self.calibration_config = original

        return run_batch(files, output_folder, transform, self.processing_config.jpeg_quality,
                         overwrite, progress_callback)
