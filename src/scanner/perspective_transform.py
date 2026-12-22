import numpy as np

from . import geometry


class PerspectiveTransformer:
    order_points = staticmethod(geometry.order_points)

    def four_point_transform(self, image: np.ndarray, pts: np.ndarray, 
                           margin: int = 0) -> np.ndarray:
        """
        Применяет преобразование перспективы к четырехугольной области
        """
        rect = self.order_points(pts)
        (tl, tr, br, bl) = rect
        
        # Вычисляем ширину новой картинки
        widthA = np.linalg.norm(br - bl)
        widthB = np.linalg.norm(tr - tl)
        maxWidth = max(int(widthA), int(widthB))
        
        # Вычисляем высоту новой картинки
        heightA = np.linalg.norm(tr - br)
        heightB = np.linalg.norm(tl - bl)
        maxHeight = max(int(heightA), int(heightB))
        
        # Добавляем отступы
        maxWidth += 2 * margin
        maxHeight += 2 * margin

        return geometry.warp(image, rect, maxWidth, maxHeight, margin, margin)
