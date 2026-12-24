"""Existing contour detection methods, operating on BGR arrays."""
from typing import Optional, Tuple

import cv2
import numpy as np

from contentsonly.core.profile import CalibrationConfig


class Heuristics:
    def __init__(self, calibration_config: CalibrationConfig):
        self.calibration_config = calibration_config

    def _light_masks(self, gray):
        """Generate masks in the original order, stopping at the first accepted contour."""
        # Метод 1: Используем информацию из калибровки
        if self.calibration_config.avg_color is not None and self.calibration_config.avg_bg_color is not None:
            doc_brightness = np.mean(self.calibration_config.avg_color)
            bg_brightness = np.mean(self.calibration_config.avg_bg_color)

            # Используем образцы фона из калибровки
            if len(self.calibration_config.bg_samples) > 0:
                bg_brightnesses = [np.mean(sample) for sample in self.calibration_config.bg_samples]
                bg_brightness = np.mean(bg_brightnesses)

            if doc_brightness > bg_brightness + 20:
                # Пробуем несколько порогов вокруг среднего (более широкий диапазон)
                for offset in [-15, -10, -5, 0, 5, 10, 15]:
                    threshold_value = int((doc_brightness + bg_brightness) / 2) + offset
                    threshold_value = max(60, min(240, threshold_value))
                    _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
                    yield binary

        # Метод 2: Otsu автоматический порог
        _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield binary_otsu

        # Метод 3: Адаптивный порог (несколько вариантов)
        for block_size in [11, 15, 21]:
            binary_adaptive = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size, 10
            )
            yield binary_adaptive

    def _find_light_on_dark(self, image: np.ndarray) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for binary in self._light_masks(gray):
            # Морфологические операции для улучшения маски
            # ВАЖНО: Более агрессивная обработка чтобы захватить весь документ, а не только текст
            kernel_small = np.ones((3, 3), np.uint8)
            kernel_medium = np.ones((7, 7), np.uint8)
            kernel_large = np.ones((11, 11), np.uint8)

            # Удаляем мелкий шум
            binary_clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=1)
            # Заполняем пробелы внутри документа (более агрессивно)
            binary_clean = cv2.morphologyEx(binary_clean, cv2.MORPH_CLOSE, kernel_medium, iterations=4)
            # Расширяем чтобы захватить края документа и поля
            binary_clean = cv2.dilate(binary_clean, kernel_large, iterations=3)

            # Сначала пробуем строгий режим
            contour = self._find_best_contour(binary_clean, image.shape, strict=True)
            if contour is not None:
                # Расширяем контур чтобы захватить весь документ с полями
                contour = self._expand_contour_slightly(contour, image.shape)
                # Проверяем что контур разумный
                if self._validate_contour(contour, image.shape):
                    return contour

            # Если строгий режим не нашел, пробуем нестрогий режим с поддержкой вертикальных документов
            contour = self._find_best_contour(binary_clean, image.shape, strict=False, allow_vertical=True)
            if contour is not None:
                # Расширяем контур чтобы захватить весь документ с полями
                contour = self._expand_contour_slightly(contour, image.shape)
                # Проверяем что контур разумный
                if self._validate_contour(contour, image.shape):
                    return contour

        return None

    def _find_document_edges(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Специальный метод для поиска краев документа (не текста, а краев бумаги)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Используем информацию из калибровки о цвете документа
        if self.calibration_config.avg_color is not None and self.calibration_config.avg_bg_color is not None:
            doc_brightness = np.mean(self.calibration_config.avg_color)
            bg_brightness = np.mean(self.calibration_config.avg_bg_color)

            if len(self.calibration_config.bg_samples) > 0:
                bg_brightnesses = [np.mean(sample) for sample in self.calibration_config.bg_samples]
                bg_brightness = np.mean(bg_brightnesses)

            # Если документ светлее фона, используем бинаризацию
            if doc_brightness > bg_brightness + 15:
                # Используем более низкий порог чтобы захватить весь документ, включая поля
                threshold_value = int(bg_brightness + (doc_brightness - bg_brightness) * 0.3)
                threshold_value = max(70, min(220, threshold_value))

                _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
            else:
                # Fallback на Otsu
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            # Fallback на Otsu
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # ОЧЕНЬ агрессивная морфологическая обработка чтобы захватить весь документ
        kernel_medium = np.ones((15, 15), np.uint8)
        kernel_large = np.ones((25, 25), np.uint8)

        # Заполняем все пробелы внутри документа (включая пробелы между строками текста)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large, iterations=5)
        # Расширяем чтобы захватить края документа
        binary = cv2.dilate(binary, kernel_medium, iterations=4)

        # Ищем контуры
        contour = self._find_best_contour(binary, image.shape, strict=True)
        if contour is not None:
            # Расширяем контур чтобы захватить весь документ с полями
            contour = self._expand_contour_slightly(contour, image.shape)
            if self._validate_contour(contour, image.shape):
                return contour

        return None

    def _expand_contour_slightly(self, contour: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
        """Расширяет контур чтобы захватить весь документ с полями и фоном (увеличивает размер на 15-20%)"""
        h, w = image_shape[:2]

        try:
            # Преобразуем контур в массив точек
            if len(contour.shape) == 3:
                pts = contour.reshape(-1, 2).astype(np.float32)
            else:
                pts = contour.astype(np.float32)

            if len(pts) < 4:
                return contour

            # Вычисляем размеры контура
            x_coords = pts[:, 0]
            y_coords = pts[:, 1]
            width = np.max(x_coords) - np.min(x_coords)
            height = np.max(y_coords) - np.min(y_coords)

            # Определяем соотношение сторон для длинных документов
            aspect_ratio = height / width if width > 0 else 1.0
            is_vertical = aspect_ratio > 2.0

            # УВЕЛИЧИВАЕМ расширение: 15-20% от размера контура
            # Для вертикальных документов используем больший отступ
            expand_ratio_x = 0.18 if is_vertical else 0.15
            expand_ratio_y = 0.20 if is_vertical else 0.15

            # Минимум 25 пикселей, максимум 80 для длинных документов
            expand_x = max(25, min(80 if is_vertical else 60, int(width * expand_ratio_x)))
            expand_y = max(25, min(100 if is_vertical else 80, int(height * expand_ratio_y)))

            # Вычисляем центр
            center_x = (np.min(x_coords) + np.max(x_coords)) / 2
            center_y = (np.min(y_coords) + np.max(y_coords)) / 2

            # Расширяем каждую точку от центра пропорционально
            expanded_pts = pts.copy()
            for i in range(len(expanded_pts)):
                dx = expanded_pts[i, 0] - center_x
                dy = expanded_pts[i, 1] - center_y

                # Расширяем пропорционально
                if abs(dx) > 0.1:
                    expanded_pts[i, 0] += (dx / abs(dx)) * expand_x if dx != 0 else 0
                if abs(dy) > 0.1:
                    expanded_pts[i, 1] += (dy / abs(dy)) * expand_y if dy != 0 else 0

            # Ограничиваем точками в пределах изображения
            expanded_pts[:, 0] = np.clip(expanded_pts[:, 0], 0, w - 1)
            expanded_pts[:, 1] = np.clip(expanded_pts[:, 1], 0, h - 1)

            # Возвращаем в исходном формате
            if len(contour.shape) == 3:
                return expanded_pts.reshape(-1, 1, 2).astype(np.int32)
            else:
                return expanded_pts.astype(np.int32)
        except:
            # Если ошибка, возвращаем оригинал
            return contour

    def _validate_contour(self, contour: np.ndarray, image_shape: Tuple[int, int]) -> bool:
        """Проверяет что контур валиден и разумен"""
        h, w = image_shape[:2]

        if contour is None or len(contour) < 4:
            return False

        try:
            contour_reshaped = contour.reshape(4, 2)

            # Проверяем что точки не слишком близки
            min_distance = min(h, w) * 0.05
            for i in range(4):
                for j in range(i + 1, 4):
                    dist = np.linalg.norm(contour_reshaped[i] - contour_reshaped[j])
                    if dist < min_distance:
                        return False

            # Проверяем что контур находится в пределах изображения
            for point in contour_reshaped:
                if point[0] < 0 or point[0] >= w or point[1] < 0 or point[1] >= h:
                    return False

            # Проверяем площадь контура
            area = cv2.contourArea(contour_reshaped)
            image_area = w * h
            if area < image_area * 0.01:  # Минимум 1% изображения
                return False

            return True
        except:
            return False

    def _find_by_color(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Поиск документа по цвету используя ВСЮ расширенную информацию калибровки"""
        if self.calibration_config.avg_color is None:
            return None

        # Конвертируем в LAB цветовое пространство (более восприимчиво к изменениям освещения)
        image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        avg_color_lab = cv2.cvtColor(
            np.uint8([[self.calibration_config.avg_color]]),
            cv2.COLOR_BGR2LAB
        )[0][0]

        # Используем расширенную информацию о цвете документа если доступна
        if self.calibration_config.document_color_std is not None:
            # Используем стандартное отклонение для более точного определения
            color_std_lab = cv2.cvtColor(
                np.uint8([[self.calibration_config.document_color_std]]),
                cv2.COLOR_BGR2LAB
            )[0][0]
            # Используем 2.5 стандартных отклонения для диапазона
            threshold_range = np.linalg.norm(color_std_lab) * 2.5
        else:
            # Fallback на базовый порог из калибровки
            threshold_range = self.calibration_config.color_threshold * 1.5

        # Вычисляем разницу в LAB пространстве (более точная метрика)
        color_diff = np.linalg.norm(
            image_lab.astype(np.float32) - avg_color_lab.astype(np.float32),
            axis=2
        )

        # ДОПОЛНИТЕЛЬНО: Используем информацию о фоне для улучшения детекции
        # Исключаем области которые похожи на фон
        if self.calibration_config.avg_bg_color is not None and len(self.calibration_config.bg_samples) > 0:
            # Вычисляем разницу с фоном
            avg_bg_color_lab = cv2.cvtColor(
                np.uint8([[self.calibration_config.avg_bg_color]]),
                cv2.COLOR_BGR2LAB
            )[0][0]

            bg_diff = np.linalg.norm(
                image_lab.astype(np.float32) - avg_bg_color_lab.astype(np.float32),
                axis=2
            )

            # Если пиксель ближе к фону чем к документу, исключаем его
            bg_threshold = self.calibration_config.color_threshold * 0.8
            bg_mask = bg_diff < bg_threshold
            color_diff[bg_mask] = 255  # Помечаем как фон (будет исключено)

        # Адаптивный порог с учетом расширенной информации
        threshold = max(20, min(80, threshold_range))

        # Бинаризация
        _, binary = cv2.threshold(
            color_diff.astype(np.uint8),
            int(threshold),
            255,
            cv2.THRESH_BINARY_INV
        )

        # Улучшенные морфологические операции (более агрессивные чтобы захватить весь документ)
        kernel_small = np.ones((3, 3), np.uint8)
        kernel_medium = np.ones((7, 7), np.uint8)
        kernel_large = np.ones((11, 11), np.uint8)

        # Удаляем шум
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=1)
        # Заполняем пробелы (более агрессивно)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large, iterations=3)
        # Расширяем чтобы захватить поля документа
        binary = cv2.dilate(binary, kernel_medium, iterations=2)

        contour = self._find_best_contour(binary, image.shape, strict=True)
        if contour is not None:
            contour = self._expand_contour_slightly(contour, image.shape)
            if self._validate_contour(contour, image.shape):
                return contour
        return None

    def _find_by_edges(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Улучшенный поиск документа по краям"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Предобработка: уменьшаем шум
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

        # Пробуем несколько наборов параметров Canny для большей надежности
        edge_results = []

        # Набор 1: Адаптивные параметры на основе калибровки
        if self.calibration_config.edge_threshold > 0:
            low_threshold = max(30, int(self.calibration_config.edge_threshold * 0.5))
            high_threshold = min(200, int(self.calibration_config.edge_threshold * 1.5))
            edges1 = cv2.Canny(gray, low_threshold, high_threshold)
            edge_results.append(edges1)

        # Набор 2: Автоматический выбор порогов
        median = np.median(gray)
        low_threshold = int(max(0, 0.7 * median))
        high_threshold = int(min(255, 1.3 * median))
        edges2 = cv2.Canny(gray, low_threshold, high_threshold)
        edge_results.append(edges2)

        # Набор 3: Более чувствительные пороги для слабых краев
        low_threshold = int(max(0, 0.5 * median))
        high_threshold = int(min(255, 1.5 * median))
        edges3 = cv2.Canny(gray, low_threshold, high_threshold)
        edge_results.append(edges3)

        # Набор 4: Фиксированные пороги для документов на темном фоне
        edges4 = cv2.Canny(gray, 50, 150)
        edge_results.append(edges4)

        # Пробуем каждый набор краев
        for edges in edge_results:
            # Улучшаем края: соединяем близкие линии
            kernel = np.ones((5, 5), np.uint8)
            edges_processed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
            edges_processed = cv2.dilate(edges_processed, kernel, iterations=1)

            contour = self._find_best_contour(edges_processed, image.shape, strict=True)
            if contour is not None:
                # Расширяем контур чтобы захватить весь документ
                contour = self._expand_contour_slightly(contour, image.shape)
                if self._validate_contour(contour, image.shape):
                    return contour

        # Если ничего не нашли, пробуем с ослабленными ограничениями
        for edges in edge_results:
            kernel = np.ones((7, 7), np.uint8)
            edges_processed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
            edges_processed = cv2.dilate(edges_processed, kernel, iterations=2)

            contour = self._find_best_contour(edges_processed, image.shape, strict=False)
            if contour is not None:
                # Расширяем контур чтобы захватить весь документ
                contour = self._expand_contour_slightly(contour, image.shape)
                if self._validate_contour(contour, image.shape):
                    return contour

        return None

    def _find_by_texture(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Поиск документа по текстуре (для текстовых документов)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Улучшенная предобработка
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

        # Адаптивный порог для текста с большим размером блока
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15, 5
        )

        # Морфологические операции для текстовых областей
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        contour = self._find_best_contour(binary, image.shape, strict=True)
        if contour is not None:
            contour = self._expand_contour_slightly(contour, image.shape)
            if self._validate_contour(contour, image.shape):
                return contour
        return None

    def _find_best_contour(self, binary: np.ndarray, image_shape: Tuple[int, int],
                          strict: bool = True, allow_vertical: bool = False) -> Optional[np.ndarray]:
        """Находит лучший контур удовлетворяющий параметрам калибровки

        Args:
            binary: Бинарное изображение
            image_shape: Размеры изображения (h, w)
            strict: Использовать строгие проверки калибровки
            allow_vertical: Разрешить вертикально вытянутые документы (до 10:1)
        """
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Сортируем контуры по площади (от большего к меньшему)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        h, w = image_shape[:2]
        image_area = w * h
        best_contour = None
        best_score = -1  # Начинаем с -1 чтобы принимать контуры с score = 0

        # Проверяем до 20 крупнейших контуров
        for idx, contour in enumerate(contours[:20]):
            area = cv2.contourArea(contour)

            # Минимальная площадь (хотя бы 2% изображения - очень мягкое требование)
            if area < image_area * 0.02:
                continue

            area_ratio = area / image_area

            # Пробуем разные epsilon для аппроксимации
            found_valid_approx = False
            approx = None
            for eps_factor in [0.01, 0.015, 0.02, 0.03, 0.05]:
                epsilon = eps_factor * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)

                # Нужно минимум 4 точки для прямоугольника
                if len(approx) < 4:
                    continue

                # Если больше 4 точек, пытаемся упростить
                if len(approx) > 4:
                    # Пробуем более агрессивное упрощение
                    for eps_factor2 in [0.05, 0.08, 0.1]:
                        epsilon2 = eps_factor2 * cv2.arcLength(contour, True)
                        approx2 = cv2.approxPolyDP(contour, epsilon2, True)
                        if len(approx2) == 4:
                            approx = approx2
                            break

                    # Если все еще больше 4, берем первые 4 или используем выпуклую оболочку
                    if len(approx) > 4:
                        hull = cv2.convexHull(contour)
                        if len(hull) >= 4:
                            # Берем 4 точки из выпуклой оболочки
                            if len(hull) == 4:
                                approx = hull
                            else:
                                # Выбираем 4 точки с максимальными расстояниями
                                approx = hull[:4]  # Просто берем первые 4

                # Проверяем выпуклость (более мягкая проверка)
                try:
                    is_convex = cv2.isContourConvex(approx)
                    if not is_convex:
                        # Проверяем solidity - если достаточно выпуклый, принимаем
                        hull = cv2.convexHull(approx)
                        hull_area = cv2.contourArea(hull)
                        contour_area = cv2.contourArea(approx)
                        if hull_area > 0:
                            solidity = contour_area / hull_area
                            if solidity < 0.85:  # Недостаточно выпуклый
                                continue
                except:
                    # Если ошибка при проверке, пропускаем этот epsilon
                    continue

                # Если дошли сюда, у нас есть валидный approx
                found_valid_approx = True
                break  # Выходим из цикла epsilon

            # Если не нашли валидный approx, пропускаем этот контур
            if not found_valid_approx or approx is None:
                continue

            # Вычисляем соотношение сторон для проверки
            rect = cv2.minAreaRect(approx)
            width, height = rect[1]
            if min(width, height) < 10:  # Слишком маленький
                continue

            aspect_ratio = max(width, height) / min(width, height)

            if strict:
                # Строгие проверки с калибровкой
                # Проверяем площадь (с более мягкими границами если диапазон слишком узкий)
                area_min, area_max = self.calibration_config.area_range
                if area_min > 0 and area_max > 0:
                    # Расширяем диапазон на 20% для большей гибкости
                    area_min = max(0.05, area_min * 0.8)
                    area_max = min(0.95, area_max * 1.2)
                    if not (area_min <= area_ratio <= area_max):
                        continue

                # Проверяем соотношение сторон (с поддержкой вертикальных документов)
                aspect_min, aspect_max = self.calibration_config.aspect_ratio_range
                if aspect_min > 0 and aspect_max > 0:
                    # Если разрешены вертикальные документы, значительно расширяем диапазон
                    if allow_vertical:
                        # Для вертикальных документов: расширяем до 10:1
                        aspect_min = max(1.0, aspect_min * 0.5)  # Еще более мягкая нижняя граница
                        aspect_max = min(10.0, max(aspect_max * 2.0, 8.0))  # Разрешаем до 10:1
                    else:
                        # Обычная логика с более мягкими границами
                        aspect_min = max(1.0, aspect_min * 0.7)
                        aspect_max = min(10.0, aspect_max * 1.3)

                    if not (aspect_min <= aspect_ratio <= aspect_max):
                        continue
            else:
                # Ослабленные проверки - только базовые требования
                if min(width, height) < 20:  # Минимальный размер
                    continue

                # Для вертикальных документов разрешаем до 10:1, иначе до 5:1
                max_aspect = 10.0 if allow_vertical else 5.0
                if aspect_ratio > max_aspect:
                    continue

            # Оцениваем контур
            if strict:
                score = self._score_contour(approx, area_ratio, aspect_ratio, image_area)
            else:
                # Простая оценка для ослабленного режима
                score = area_ratio  # Просто предпочитаем большие контуры

            if score > best_score:
                best_score = score
                best_contour = approx

        return best_contour

    def _find_with_relaxed_constraints(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Поиск с ослабленными ограничениями калибровки"""
        # Пробуем все методы с ослабленными ограничениями
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

        # Адаптивный Canny
        median = np.median(gray)
        low_threshold = int(max(0, 0.5 * median))
        high_threshold = int(min(255, 1.5 * median))
        edges = cv2.Canny(gray, low_threshold, high_threshold)

        # Более агрессивная обработка краев
        kernel = np.ones((7, 7), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
        edges = cv2.dilate(edges, kernel, iterations=2)

        contour = self._find_best_contour(edges, image.shape, strict=False)
        if contour is not None:
            # Расширяем контур чтобы захватить весь документ
            contour = self._expand_contour_slightly(contour, image.shape)
            if self._validate_contour(contour, image.shape):
                return contour
        return None

    def _find_any_large_rectangle(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Находит любой большой прямоугольный контур без ограничений калибровки"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Предобработка
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

        h, w = image.shape[:2]
        image_area = w * h

        # Множественные попытки с разными параметрами Canny
        for low, high in [(30, 100), (50, 150), (70, 200), (100, 250)]:
            edges = cv2.Canny(gray, low, high)
            kernel = np.ones((5, 5), np.uint8)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
            edges = cv2.dilate(edges, kernel, iterations=1)

            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            contours = sorted(contours, key=cv2.contourArea, reverse=True)

            # Проверяем больше контуров (до 10)
            for contour in contours[:10]:
                area = cv2.contourArea(contour)
                # Более мягкое требование к площади - минимум 5% изображения
                if area < image_area * 0.05:
                    continue

                # Пробуем разные epsilon для аппроксимации (более широкий диапазон)
                for eps_factor in [0.01, 0.02, 0.03, 0.05, 0.08, 0.1]:
                    epsilon = eps_factor * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)

                    # Принимаем контуры с 4 точками (идеально) или близкие к 4
                    if len(approx) >= 4:
                        # Если больше 4 точек, пытаемся упростить еще больше
                        if len(approx) > 4:
                            epsilon = 0.1 * cv2.arcLength(contour, True)
                            approx = cv2.approxPolyDP(contour, epsilon, True)
                            if len(approx) != 4:
                                # Берем первые 4 точки если не удалось упростить
                                if len(approx) > 4:
                                    # Находим 4 угловые точки
                                    hull = cv2.convexHull(contour)
                                    if len(hull) >= 4:
                                        # Берем 4 точки из выпуклой оболочки
                                        # Выбираем точки с максимальными расстояниями
                                        distances = []
                                        for i in range(len(hull)):
                                            for j in range(i+1, len(hull)):
                                                dist = np.linalg.norm(hull[i] - hull[j])
                                                distances.append((dist, i, j))
                                        distances.sort(reverse=True)
                                        # Берем 4 точки которые образуют наибольшие расстояния
                                        selected_indices = set()
                                        for dist, i, j in distances[:6]:
                                            selected_indices.add(i)
                                            selected_indices.add(j)
                                            if len(selected_indices) >= 4:
                                                break
                                        if len(selected_indices) >= 4:
                                            approx = hull[list(selected_indices)[:4]]

                        # Проверяем что это разумный контур
                        if len(approx) >= 4:
                            # Проверяем выпуклость (если возможно)
                            try:
                                if not cv2.isContourConvex(approx):
                                    # Если не выпуклый, проверяем что это не слишком плохо
                                    hull = cv2.convexHull(approx)
                                    hull_area = cv2.contourArea(hull)
                                    contour_area = cv2.contourArea(approx)
                                    if hull_area > 0:
                                        solidity = contour_area / hull_area
                                        if solidity < 0.7:  # Слишком невыпуклый
                                            continue
                            except:
                                pass

                            # Берем первые 4 точки
                            if len(approx) > 4:
                                approx = approx[:4]

                            # Проверяем размеры
                            rect = cv2.minAreaRect(approx)
                            width, height = rect[1]
                            if min(width, height) < 20:  # Минимальный размер
                                continue

                            aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
                            if aspect_ratio > 10.0:  # Не слишком вытянутый
                                continue

                            # Если дошли сюда - нашли подходящий контур
                            contour_result = approx.reshape(-1, 1, 2) if len(approx.shape) == 2 else approx
                            # Расширяем контур чтобы захватить весь документ
                            contour_result = self._expand_contour_slightly(contour_result, image.shape)
                            if self._validate_contour(contour_result, image.shape):
                                return contour_result

        # Если не нашли через края, пробуем через адаптивный порог
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 15, 5)
        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            for contour in contours[:5]:
                area = cv2.contourArea(contour)
                if area < image_area * 0.05:
                    continue

                epsilon = 0.05 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)

                if len(approx) >= 4:
                    if len(approx) > 4:
                        approx = approx[:4]
                    rect = cv2.minAreaRect(approx)
                    width, height = rect[1]
                    if min(width, height) >= 20:
                        contour_result = approx.reshape(-1, 1, 2) if len(approx.shape) == 2 else approx
                        # Расширяем контур чтобы захватить весь документ
                        contour_result = self._expand_contour_slightly(contour_result, image.shape)
                        if self._validate_contour(contour_result, image.shape):
                            return contour_result

        return None

    def _score_contour(self, contour: np.ndarray, area_ratio: float, aspect_ratio: float, image_area: float) -> float:
        """Оценивает качество контура"""
        score = 0.0

        # Оценка по площади (ближе к середине диапазона - лучше)
        area_min, area_max = self.calibration_config.area_range
        if area_min > 0 and area_max > 0:
            target_area = (area_min + area_max) / 2
            area_diff = abs(area_ratio - target_area) / max(target_area, 0.01)
            score += max(0, 1.0 - area_diff * 2)  # Усиливаем важность соответствия

        # Оценка по прямоугольности
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        contour_area = cv2.contourArea(contour)
        solidity = contour_area / hull_area if hull_area > 0 else 0
        score += solidity * 0.5  # До 0.5 баллов за прямоугольность

        # Оценка по углам (должны быть близки к 90 градусам)
        if len(contour) == 4:
            pts = contour.reshape(4, 2).astype(np.float32)
            angles = []
            for i in range(4):
                p1 = pts[i]
                p2 = pts[(i + 1) % 4]
                p3 = pts[(i + 2) % 4]

                v1 = p1 - p2
                v2 = p3 - p2

                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.arccos(cos_angle) * 180 / np.pi
                angles.append(angle)

            # Среднее отклонение от 90 градусов
            angle_deviation = np.mean([abs(a - 90) for a in angles])
            angle_score = max(0, 1.0 - angle_deviation / 45)  # Идеально 90 градусов
            score += angle_score * 0.3

        # Бонус за размер (предпочитаем более крупные документы)
        if area_ratio > 0.2:
            score += 0.2

        return score
