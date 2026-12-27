"""Shared input and output transforms for the Seg62 probability map."""
import cv2
import numpy as np

from .outlines import paper_detection

SIZE = 384


def prepare(image: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return normalized NCHW RGB pixels and the unpadding geometry."""
    h, w = image.shape[:2]
    width = max(1, round(w * SIZE / max(w, h)))
    height = max(1, round(h * SIZE / max(w, h)))
    x, y = (SIZE - width) // 2, (SIZE - height) // 2
    data = np.full((SIZE, SIZE, 3), 114, np.uint8)
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    data[y:y+height, x:x+width] = resized[:, :, ::-1]
    tensor = data.astype(np.float32) / 255
    return tensor.transpose(2, 0, 1)[None], (x, y, width, height, w, h)


def finish(prob: np.ndarray, geometry: tuple[int, ...]):
    """Recover the binary source mask, confidence and joint document outline."""
    x, y, width, height, w, h = geometry
    roi = prob[y:y+height, x:x+width]
    resized = cv2.resize(roi, (w, h))
    # OpenCV treats short column vectors as scalars.
    mask = (np.uint8(resized >= .5) * 255 if w == 1 and h <= 4
            else cv2.compare(resized, 0.5, cv2.CMP_GE))
    foreground = roi[roi >= .5]
    score = float(foreground.mean()) if foreground.size else None
    return paper_detection(mask, score)
