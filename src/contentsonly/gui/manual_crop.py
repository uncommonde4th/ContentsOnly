import logging
import shutil

from contentsonly.io.safe_output import images, is_jpeg, publish, read_frame, read_image, save_image
from contentsonly.core import geometry
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from contentsonly.gui.calibration import CalibrationConfig
from contentsonly.image_processor import CalibratedImageProcessor, ProcessingConfig

class ManualCropConfig:
    """Конфигурация для ручной обрезки с обучением на основе предыдущих обрезок"""
    def __init__(self):
        self.crop_points_history: List[List[Tuple[float, float]]] = []  # История точек в процентах
        self.image_sizes_history: List[Tuple[int, int]] = []  # История размеров изображений
        self.samples_count = 0

    def add_sample(self, points: List[Tuple[int, int]], image_size: Tuple[int, int]):
        """Добавляет образец обрезки для обучения"""
        w, h = image_size
        # Сохраняем точки в процентах
        points_normalized = [(x / w, y / h) for x, y in points]
        self.crop_points_history.append(points_normalized)
        self.image_sizes_history.append(image_size)
        self.samples_count += 1

    def get_suggested_points(self, image_size: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """Получает предложенные точки на основе истории"""
        if self.samples_count == 0:
            return None

        w, h = image_size

        # Вычисляем средние точки из истории
        if len(self.crop_points_history) > 0:
            # Берем последние несколько образцов (до 10) для более точных предсказаний
            recent_samples = self.crop_points_history[-min(10, len(self.crop_points_history)):]

            # Вычисляем средние координаты
            avg_points = []
            for i in range(4):
                x_coords = [sample[i][0] for sample in recent_samples]
                y_coords = [sample[i][1] for sample in recent_samples]

                # Используем медиану для большей устойчивости к выбросам
                avg_x = np.median(x_coords)
                avg_y = np.median(y_coords)

                avg_points.append((int(avg_x * w), int(avg_y * h)))

            return avg_points

        return None

class ManualCropManager:
    """Менеджер для ручной обрезки с интерактивными точками"""

    def __init__(self, manual_crop_config: ManualCropConfig, calibration_config: Optional[CalibrationConfig] = None, calibration_manager=None):
        self._hint_processor = None
        self.hint_source = ""
        self.processing_config = None
        self.config = manual_crop_config
        self.calibration_config = calibration_config
        self.calibration_manager = calibration_manager  # Менеджер калибровки для работы с ячейками
        self.current_points: List[Tuple[int, int]] = []
        self.current_image: Optional[np.ndarray] = None
        self.image_paths: List[str] = []
        self.current_index = 0
        self.saved_indices: set = set()  # Индексы сохраненных изображений
        self.skipped_indices: set = set()  # Индексы пропущенных изображений
        self.dragging_point_index: Optional[int] = None
        self.hover_point_index: Optional[int] = None
        self.dragging_area: bool = False
        self.drag_start_offset: Optional[Tuple[int, int]] = None  # Смещение от точки клика до центра области
        self.dragging_edge: Optional[int] = None  # Индекс стороны для перетаскивания (0-3)
        self.drag_edge_offset: Optional[Tuple[int, int]] = None  # Перпендикулярное смещение для перетаскивания стороны
        self.drag_start_mouse_pos: Optional[Tuple[int, int]] = None  # Начальная позиция мыши при перетаскивании стороны

        self.revisited = set()
        self.read_errors = []
        self.last_error = None
        self.save_warning = None
        self.originals = set()

        self.review = []

    def _reset_queue(self):
        self.review = []
        self.originals = set()
        self.current_index = 0
        self.current_image = None
        self.clear_points()
        self.saved_indices.clear()
        self.skipped_indices.clear()
        self.revisited.clear()
        self.read_errors.clear()
        self.image_paths = []

    def load_review(self, entries):
        """Use cached source-coordinate proposals, without rerunning detection."""
        self._reset_queue()
        self.review = list(entries)
        self.image_paths = [entry["path"] for entry in self.review]
        self.originals = {Path(path).resolve() for path in self.image_paths}

    def load_images_from_folder(self, folder_path: str) -> bool:
        self._reset_queue()
        try:
            self.image_paths = [str(p) for p in images(folder_path, {".jpg", ".jpeg"})]
            self.originals = {Path(p).resolve() for p in self.image_paths}
        except OSError as exc:
            self.read_errors.append(str(exc))
            self.image_paths = []
        return bool(self.image_paths)

    @property
    def current_path(self):
        if self.current_image is not None and self.current_index < len(self.image_paths):
            return Path(self.image_paths[self.current_index])
        return None

    def _open(self, index):
        path = self.image_paths[index]
        if self.review and self.review[index].get("sha"):
            from contentsonly.sessions import digest
            try:
                if Path(path).is_symlink() or digest(Path(path)) != self.review[index]["sha"]:
                    raise OSError("Session source changed")
            except OSError as exc:
                self.read_errors.append(f"{path}: {exc}")
                return None
        image = read_frame(path, self.read_errors)
        if image is None:
            return None
        if self.review and tuple(self.review[index]["source_size"]) != image.shape[1::-1]:
            self.read_errors.append(f"{path}: размеры изображения изменились")
            return None
        self.current_image = image
        self.current_index = index
        self.skipped_indices.discard(index)
        self.clear_points()
        if self.review:
            self.set_points(self.get_suggested_points())
        return image, Path(path).name

    def get_next_image(self) -> Optional[Tuple[np.ndarray, str]]:
        self.read_errors.clear()
        while self.current_index < len(self.image_paths):
            index = self.current_index
            if index not in self.saved_indices and index not in self.skipped_indices:
                result = self._open(index)
                if result is not None:
                    return result
            self.current_index += 1
        # Revisit deferred frames only after exhausting the forward queue.
        for index in sorted(self.skipped_indices - self.revisited):
            self.revisited.add(index)
            result = self._open(index)
            if result is not None:
                return result
        self.current_image = None
        self.clear_points()
        return None

    def skip_current_image(self):
        if self.current_path is not None:
            self.skipped_indices.add(self.current_index)
            self.current_index += 1
            self.current_image = None
            self.clear_points()

    def mark_saved(self):
        self.saved_indices.add(self.current_index)
        self.skipped_indices.discard(self.current_index)
        self.current_index += 1
        self.current_image = None
        self.clear_points()

    def get_previous_image(self) -> Optional[Tuple[np.ndarray, str]]:
        self.read_errors.clear()
        for index in range(self.current_index - 1, -1, -1):
            if index not in self.saved_indices:
                result = self._open(index)
                if result is not None:
                    return result
        return None

    def add_point(self, x: int, y: int) -> bool:
        """Добавляет точку для обрезки"""
        if self.current_image is None:
            return False

        if len(self.current_points) >= 4:
            return False

        self.current_points.append((x, y))
        return True

    def set_points(self, points: List[Tuple[int, int]]):
        """Устанавливает все 4 точки сразу"""
        if len(points) == 4:
            self.current_points = points.copy()

    def remove_last_point(self):
        """Удаляет последнюю добавленную точку"""
        if self.current_points:
            self.current_points.pop()

    def clear_points(self):
        """Очищает все точки"""
        self.current_points = []
        self.dragging_point_index = None
        self.hover_point_index = None
        self.dragging_area = False
        self.drag_start_offset = None
        self.dragging_edge = None
        self.drag_edge_offset = None
        self.drag_start_mouse_pos = None

    def is_point_inside_area(self, x: int, y: int) -> bool:
        """Проверяет находится ли точка внутри выделенной области"""
        if len(self.current_points) != 4:
            return False

        # Используем алгоритм ray casting для проверки точки внутри многоугольника
        points = np.array(self.current_points, dtype=np.int32)
        return cv2.pointPolygonTest(points, (x, y), False) >= 0

    def find_nearest_edge(self, x: int, y: int, threshold: int = 20) -> Optional[int]:
        """Находит ближайшую сторону области"""
        if len(self.current_points) != 4:
            return None

        min_distance = float('inf')
        nearest_edge = None

        for i in range(4):
            p1 = self.current_points[i]
            p2 = self.current_points[(i + 1) % 4]

            # Вычисляем расстояние от точки до отрезка
            # Используем формулу расстояния от точки до отрезка
            A = np.array([p1[0], p1[1]], dtype=np.float32)
            B = np.array([p2[0], p2[1]], dtype=np.float32)
            P = np.array([x, y], dtype=np.float32)

            # Вектор AB
            AB = B - A
            # Вектор AP
            AP = P - A

            # Проекция AP на AB
            ab_sq = np.dot(AB, AB)
            if ab_sq == 0:
                continue

            t = np.clip(np.dot(AP, AB) / ab_sq, 0.0, 1.0)

            # Ближайшая точка на отрезке
            closest = A + t * AB

            # Расстояние от P до ближайшей точки на отрезке
            distance = np.linalg.norm(P - closest)

            if distance < min_distance and distance <= threshold:
                min_distance = distance
                nearest_edge = i

        return nearest_edge

    def start_edge_drag(self, x: int, y: int) -> bool:
        """Начинает перетаскивание стороны"""
        if len(self.current_points) != 4:
            return False

        edge_idx = self.find_nearest_edge(x, y)
        if edge_idx is not None:
            # Вычисляем смещение от точки клика до ближайшей точки на стороне
            p1 = self.current_points[edge_idx]
            p2 = self.current_points[(edge_idx + 1) % 4]

            A = np.array([p1[0], p1[1]], dtype=np.float32)
            B = np.array([p2[0], p2[1]], dtype=np.float32)
            P = np.array([x, y], dtype=np.float32)

            AB = B - A
            AP = P - A

            ab_sq = np.dot(AB, AB)
            if ab_sq > 0:
                t = np.clip(np.dot(AP, AB) / ab_sq, 0.0, 1.0)
                closest = A + t * AB
                # Сохраняем расстояние от точки клика до стороны (перпендикулярное расстояние)
                perp_vector = P - closest
                self.drag_edge_offset = (int(perp_vector[0]), int(perp_vector[1]))
            else:
                self.drag_edge_offset = (0, 0)

            # Сохраняем начальную позицию мыши для отслеживания смещения
            self.drag_start_mouse_pos = (x, y)
            self.dragging_edge = edge_idx
            return True

        return False

    def start_area_drag(self, x: int, y: int) -> bool:
        """Начинает перетаскивание всей области"""
        if len(self.current_points) != 4:
            return False

        if not self.is_point_inside_area(x, y):
            return False

        # Вычисляем центр области
        points_array = np.array(self.current_points, dtype=np.float32)
        center = np.mean(points_array, axis=0)

        # Сохраняем смещение от точки клика до центра
        self.drag_start_offset = (int(x - center[0]), int(y - center[1]))
        self.dragging_area = True
        return True

    def find_point_at(self, x: int, y: int, threshold: int = 40) -> Optional[int]:
        """Находит точку рядом с указанными координатами"""
        for i, (px, py) in enumerate(self.current_points):
            distance = np.sqrt((x - px)**2 + (y - py)**2)
            if distance <= threshold:
                return i
        return None

    def start_drag(self, x: int, y: int) -> bool:
        """Начинает перетаскивание точки, стороны или области"""
        # Сначала проверяем перетаскивание точки
        point_idx = self.find_point_at(x, y)
        if point_idx is not None:
            self.dragging_point_index = point_idx
            return True

        # Затем проверяем перетаскивание стороны
        if len(self.current_points) == 4 and self.start_edge_drag(x, y):
            return True

        # Если не попали в точку или сторону, проверяем перетаскивание области
        if self.start_area_drag(x, y):
            return True

        return False

    def update_drag(self, x: int, y: int):
        """Обновляет позицию перетаскиваемой точки, стороны или области"""
        if self.current_image is None:
            return

        h, w = self.current_image.shape[:2]

        if self.dragging_point_index is not None:
            # Перетаскивание отдельной точки
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            self.current_points[self.dragging_point_index] = (x, y)
        elif self.dragging_edge is not None and self.drag_start_mouse_pos is not None:
            # Перетаскивание стороны - двигаем перпендикулярно направлению стороны
            edge_idx = self.dragging_edge
            p1 = self.current_points[edge_idx]
            p2 = self.current_points[(edge_idx + 1) % 4]

            # Вычисляем направление стороны
            A = np.array([p1[0], p1[1]], dtype=np.float32)
            B = np.array([p2[0], p2[1]], dtype=np.float32)
            AB = B - A
            ab_len = np.linalg.norm(AB)

            if ab_len > 0:
                # Нормализованный вектор стороны
                AB_norm = AB / ab_len

                # Перпендикулярный вектор (поворот на 90 градусов)
                perp_norm = np.array([-AB_norm[1], AB_norm[0]], dtype=np.float32)

                # Вычисляем текущую позицию курсора
                current_mouse = np.array([x, y], dtype=np.float32)

                # Находим ближайшую точку на стороне к начальной позиции мыши
                start_x, start_y = self.drag_start_mouse_pos
                start_mouse = np.array([start_x, start_y], dtype=np.float32)

                # Проекция начальной позиции мыши на сторону
                AP_start = start_mouse - A
                t_start = np.clip(np.dot(AP_start, AB_norm) / ab_len, 0.0, 1.0)
                closest_start = A + t_start * AB

                # Перпендикулярное расстояние от начальной позиции мыши до стороны
                perp_dist_start = np.dot(start_mouse - closest_start, perp_norm)

                # Проекция текущей позиции мыши на сторону
                AP_current = current_mouse - A
                t_current = np.clip(np.dot(AP_current, AB_norm) / ab_len, 0.0, 1.0)
                closest_current = A + t_current * AB

                # Перпендикулярное расстояние от текущей позиции мыши до стороны
                perp_dist_current = np.dot(current_mouse - closest_current, perp_norm)

                # Вычисляем смещение стороны (разница перпендикулярных расстояний)
                perp_displacement = perp_dist_current - perp_dist_start

                # Применяем смещение к обеим точкам стороны в перпендикулярном направлении
                displacement_vector = perp_norm * perp_displacement

                new_p1 = (int(p1[0] + displacement_vector[0]), int(p1[1] + displacement_vector[1]))
                new_p2 = (int(p2[0] + displacement_vector[0]), int(p2[1] + displacement_vector[1]))

                # Ограничиваем координаты
                new_p1 = (max(0, min(new_p1[0], w - 1)), max(0, min(new_p1[1], h - 1)))
                new_p2 = (max(0, min(new_p2[0], w - 1)), max(0, min(new_p2[1], h - 1)))

                # Обновляем точки
                new_points = list(self.current_points)
                new_points[edge_idx] = new_p1
                new_points[(edge_idx + 1) % 4] = new_p2
                self.current_points = new_points

                # Обновляем начальную позицию мыши для следующего кадра
                self.drag_start_mouse_pos = (x, y)
        elif self.dragging_area and self.drag_start_offset is not None:
            # Перетаскивание всей области
            # Вычисляем новый центр области
            new_center_x = x - self.drag_start_offset[0]
            new_center_y = y - self.drag_start_offset[1]

            # Вычисляем текущий центр
            points_array = np.array(self.current_points, dtype=np.float32)
            current_center = np.mean(points_array, axis=0)

            # Вычисляем смещение
            dx = new_center_x - current_center[0]
            dy = new_center_y - current_center[1]

            # Применяем смещение ко всем точкам
            new_points = []
            for px, py in self.current_points:
                new_x = int(px + dx)
                new_y = int(py + dy)

                # Ограничиваем координаты пределами изображения
                new_x = max(0, min(new_x, w - 1))
                new_y = max(0, min(new_y, h - 1))

                new_points.append((new_x, new_y))

            self.current_points = new_points

    def end_drag(self):
        """Заканчивает перетаскивание"""
        self.dragging_point_index = None
        self.dragging_area = False
        self.drag_start_offset = None
        self.dragging_edge = None
        self.drag_edge_offset = None

    def update_hover(self, x: int, y: int):
        """Обновляет индекс точки под курсором"""
        self.hover_point_index = self.find_point_at(x, y)

    def get_annotated_image(self) -> Optional[np.ndarray]:
        """Возвращает изображение с отмеченными точками и контуром"""
        if self.current_image is None:
            return None

        image = self.current_image.copy()

        # Рисуем контур если есть 4 точки
        if len(self.current_points) == 4:
            points = np.array(self.current_points, dtype=np.int32)

            # Если перетаскиваем область или сторону, используем другой цвет
            if self.dragging_area or self.dragging_edge is not None:
                cv2.polylines(image, [points], True, (255, 255, 0), 4)  # Желтый при перетаскивании
                overlay = image.copy()
                cv2.fillPoly(overlay, [points], (255, 255, 0))
                cv2.addWeighted(overlay, 0.25, image, 0.75, 0, image)
            else:
                cv2.polylines(image, [points], True, (0, 255, 0), 3)  # Зеленый обычно
                overlay = image.copy()
                cv2.fillPoly(overlay, [points], (0, 255, 0))
                cv2.addWeighted(overlay, 0.2, image, 0.8, 0, image)

        if self.review and len(self.current_points) == 4:
            # Show the exact saved rectangle after moving an individual corner.
            x, y, w, h = cv2.boundingRect(points)
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (0, 215, 255), 7)

        # Рисуем точки с улучшенным визуальным отображением (увеличенные размеры)
        for i, (x, y) in enumerate(self.current_points):
            # Определяем цвет и размер точки (увеличено еще больше)
            if self.dragging_point_index == i:
                color = (255, 255, 0)  # Желтый для перетаскиваемой
                radius = 40
                thickness = 5
            elif self.hover_point_index == i:
                color = (0, 255, 255)  # Голубой для наведения
                radius = 32
                thickness = 4
            else:
                color = (0, 0, 255)  # Красный для обычных
                radius = 28
                thickness = 4

            # Рисуем внешний круг (белый фон)
            cv2.circle(image, (x, y), radius + 6, (255, 255, 255), -1)
            # Рисуем основной круг
            cv2.circle(image, (x, y), radius, color, thickness)
            # Рисуем внутренний круг
            cv2.circle(image, (x, y), radius - 8, color, -1)

            # Номер точки (увеличенный шрифт)
            font_scale = 1.5
            cv2.putText(image, str(i + 1), (x + radius + 15, y - radius - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 4)
            cv2.putText(image, str(i + 1), (x + radius + 15, y - radius - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3)

        # Добавляем инструкцию
        if len(self.current_points) < 4:
            instruction = f"Щелкните 4 угла документа (по часовой стрелке) - {len(self.current_points)}/4"
        else:
            if self.dragging_area:
                instruction = "Перетаскивание области... Отпустите кнопку мыши для завершения"
            elif self.dragging_edge is not None:
                instruction = "Перетаскивание стороны... Отпустите кнопку мыши для завершения"
            else:
                instruction = "Все точки отмечены! Перетащите точки, стороны или область для корректировки, затем сохраните результат"

        cv2.putText(image, instruction, (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(image, instruction, (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)

        return image

    def crop_image(self) -> Optional[np.ndarray]:
        """Обрезает изображение по текущим точкам (простая обрезка по прямоугольнику)"""
        if self.current_image is None or len(self.current_points) != 4:
            return None

        if self.review:
            x, y, w, h = cv2.boundingRect(np.asarray(self.current_points, dtype=np.int32))
            if w < 2 or h < 2 or x < 0 or y < 0 or x + w > self.current_image.shape[1] or y + h > self.current_image.shape[0]:
                raise ValueError("Недопустимая рамка")
            return self.current_image[y:y + h, x:x + w]
        return geometry.rectangular_crop(self.current_image, self.current_points)

    def save_full_frame(self, output_path, overwrite=False, *, jpeg_quality=85):
        """Save the uncalibrated full frame with the selected JPEG quality."""
        source = self.current_path
        if source is None:
            self.last_error = "Нет текущего изображения"
            return False
        self.save_warning = None
        try:
            if is_jpeg(Path(output_path)):
                save_image(output_path, read_image(source), int(jpeg_quality), self.originals, overwrite)
            else:
                publish(output_path, self.originals, overwrite, lambda temp: shutil.copyfile(source, temp))
        except Exception as exc:
            self.last_error = str(exc)
            return False
        self.mark_saved()
        return True

    def save_crop(self, output_path: str, jpeg_quality: int = 85, overwrite=False) -> bool:
        self.last_error = self.save_warning = None
        if self.current_path is None or len(self.current_points) != 4:
            self.last_error = "Выберите изображение и отметьте четыре точки"
            return False
        try:
            cropped = self.crop_image()
            if cropped is None:
                raise ValueError("Не удалось обрезать изображение")
            save_image(output_path, cropped, max(60, min(100, int(jpeg_quality))),
                       self.originals, overwrite)
        except Exception as exc:
            self.last_error = str(exc)
            return False

        if self.review:
            self.mark_saved()
            return True

        try:
            self._record_sample()
        except Exception as exc:
            self.save_warning = f"Файл записан, ошибка обновления калибровки: {exc}"
        self.mark_saved()
        return True

    def _record_sample(self):
        # Добавляем в калибровку для улучшения алгоритма
        if self.calibration_manager is not None:
            logging.getLogger(__name__).debug("🔧 Добавляем в калибровку для улучшения алгоритма...")
            # Используем менеджер калибровки для сохранения в ячейку
            temp_config = CalibrationConfig()
            temp_config.analyze_calibration_image(self.current_image, self.current_points)

            # Определяем формат и сохраняем в соответствующую ячейку
            h, w = self.current_image.shape[:2]
            aspect_ratio, size_category = self.calibration_manager._determine_format(self.current_points, (w, h))
            area_ratio = temp_config.document_area_ratio

            # Ищем подходящую ячейку
            matching_cell = self.calibration_manager._find_matching_cell(aspect_ratio, area_ratio)

            if matching_cell is not None:
                # Объединяем с существующей ячейкой
                self.calibration_manager._merge_calibration(matching_cell, temp_config)
                logging.getLogger(__name__).debug(f"   ✅ Калибровка объединена с существующей ячейкой (образцов: {matching_cell.calibration_samples})")
            else:
                # Создаем новую ячейку
                if len(self.calibration_manager.calibration_cells) >= self.calibration_manager.max_cells:
                    self.calibration_manager.calibration_cells.sort(key=lambda c: c.calibration_samples)
                    removed = self.calibration_manager.calibration_cells.pop(0)
                    logging.getLogger(__name__).debug(f"   🗑️  Удалена ячейка с {removed.calibration_samples} образцами")

                new_cell = self.calibration_manager._create_new_cell(temp_config, aspect_ratio, size_category)
                self.calibration_manager.calibration_cells.append(new_cell)
                logging.getLogger(__name__).debug(f"   ✅ Создана новая ячейка калибровки (образцов: {new_cell.calibration_samples})")

            # Обновляем основную конфигурацию
            self.calibration_manager._update_main_config()
            self.calibration_config = self.calibration_manager.config
        elif self.calibration_config is not None:
            # Fallback на старый метод
            logging.getLogger(__name__).debug("🔧 Добавляем в калибровку для улучшения алгоритма...")
            self.calibration_config.analyze_calibration_image(self.current_image, self.current_points)
            logging.getLogger(__name__).debug(f"   ✅ Калибровка обновлена (образцов: {self.calibration_config.calibration_samples})")

        # Добавляем образец для истории ручной обрезки
        h, w = self.current_image.shape[:2]
        self.config.add_sample(self.current_points, (w, h))

    def get_suggested_points(self) -> Optional[List[Tuple[int, int]]]:
        """Получает предложенные точки используя алгоритм из автоматической обработки"""
        if self.current_image is None:
            return None

        h, w = self.current_image.shape[:2]

        if self.review:
            x0, y0, x1, y1 = self.review[self.current_index]["bounds"]
            return [(x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1)]

        logging.getLogger(__name__).debug("🔍 Анализ изображения для подсказки обрезки...")

        try:
            self.hint_source = ""
            config = self.processing_config or ProcessingConfig(model=None)
            if self._hint_processor is None:
                self._hint_processor = CalibratedImageProcessor(config, self.calibration_config)
            processor = self._hint_processor
            if self.processing_config or (self.calibration_config and self.calibration_config.calibrated):
                if self.calibration_config:
                    processor.calibration_config = self.calibration_config
                detection = processor.detect(self.current_image)
                contour = detection.contour
                notes = " · ".join(note.message or note.code for note in detection.diagnostics)
                self.hint_source = f"Подсказка: {detection.model or detection.method}"
                if notes:
                    self.hint_source += f" · {notes}"
            else:
                contour = processor._find_with_relaxed_constraints(self.current_image)
                if contour is None:
                    contour = processor._find_any_large_rectangle(self.current_image)

            if contour is not None:
                # Преобразуем контур в список точек
                points = contour.reshape(4, 2).tolist()
                detected_points = [(int(p[0]), int(p[1])) for p in points]
                logging.getLogger(__name__).debug(f"   ✅ Документ найден алгоритмом автоматической обработки: {detected_points}")
                return detected_points
            else:
                logging.getLogger(__name__).debug("   ⚠️ Алгоритм автоматической обработки не нашел документ")

        except Exception as e:
            logging.getLogger(__name__).debug(f"   ⚠️ Ошибка при использовании алгоритма автоматической обработки: {e}")
            logging.getLogger(__name__).exception("Hint detection failed")

        # Если ничего не нашли, пробуем использовать только историю как fallback
        logging.getLogger(__name__).debug("   Используем историю как fallback...")
        historical_points = self.config.get_suggested_points((w, h))
        if historical_points:
            self.hint_source = "Подсказка из истории. " + self.hint_source
            logging.getLogger(__name__).debug(f"   ✅ Используем точки из истории: {historical_points}")
        else:
            logging.getLogger(__name__).debug("   ❌ Подсказка недоступна")
        return historical_points

    def get_progress(self) -> Tuple[int, int]:
        """Возвращает прогресс обработки"""
        processed = len(self.saved_indices)
        total = len(self.image_paths)
        return processed, total

    def has_more_images(self) -> bool:
        """Проверяет есть ли еще изображения"""
        return (self.current_index < len(self.image_paths)
                or bool(self.skipped_indices - self.revisited))

