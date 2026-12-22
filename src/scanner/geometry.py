"""Shared pixel geometry. Bounds are (left, top, right, bottom), right/bottom excluded."""
from typing import Tuple

import cv2
import numpy as np

Bounds = Tuple[int, int, int, int]


def order_points(pts):
    """Preserve the detector's sum/difference ordering, including tie handling."""
    pts = np.asarray(pts).reshape(4, 2)
    sums = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    indices = [sums.argmin(), diff.argmin(), sums.argmax(), diff.argmax()]
    return pts[indices].astype(np.float32)


def margins(width, height):
    ratio = 0.02 if height / width > 2.0 else 0.015
    return max(15, int(width * ratio)), max(15, int(height * ratio))


def crop_bounds(shape, points) -> Bounds:
    h, w = shape[:2]
    pts = np.asarray(points).reshape(4, 2)
    x0, y0 = map(int, pts.min(axis=0))
    x1, y1 = map(int, pts.max(axis=0))
    dx, dy = margins(x1 - x0, y1 - y0)
    return max(0, x0 - dx), max(0, y0 - dy), min(w, x1 + dx), min(h, y1 + dy)


def rectangular_crop(image, pts):
    """Return a view of the input, as in the original array API."""
    x0, y0, x1, y1 = crop_bounds(image.shape, pts)
    return image[y0:y1, x0:x1]


def warp(image, rect, width, height, dx, dy, border=(0, 0, 0)):
    dst = np.array([[dx, dy], [width - 1 - dx, dy],
                    [width - 1 - dx, height - 1 - dy], [dx, height - 1 - dy]],
                   dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border)
