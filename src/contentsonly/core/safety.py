"""Conservative rectangular proposals in decoded source coordinates."""
import math
from dataclasses import replace

import cv2
import numpy as np

from contentsonly.results import Diagnostic, Status


def _union(boxes):
    boxes = np.asarray(boxes)
    return np.r_[boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)]


def _regions(gray):
    """Estimate paper and clusters of dark strokes independently of the primary detector."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    background = np.median(np.r_[blur[0], blur[-1], blur[:, 0], blur[:, -1]])
    contrast = np.percentile(blur, 95) - background
    mask = (blur > background + max(8, contrast * .14)).astype(np.uint8)
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    paper = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if min(width / w, height / h) > .08 and cv2.contourArea(contour) > .012 * h * w:
            paper.append((x, y, x + width, y + height))

    # Group nearby strokes. A thin rail at the frame edge is rarely a line of writing.
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    density = cv2.boxFilter((ink > 24).astype(np.float32), -1, (19, 19))
    _, _, stats, _ = cv2.connectedComponentsWithStats((density > .08).astype(np.uint8))
    strokes = [(x, y, x + width, y + height) for x, y, width, height, area in stats[1:]
               if area > .001 * h * w and width > .035 * w and height > .035 * h]
    return paper, strokes


def _iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return overlap / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - overlap)


def protect(image, result, *, copy, extra_boxes=()):
    """Expand a primary proposal. Withhold pixels whenever confirmation is needed."""
    w, h = result.source_size
    full = (0, 0, w, h)
    # Preserve the no-content skip for a constant frame. Legacy contour-only
    # callers can also supply explicit bounds for an otherwise uniform array.
    unreliable = any(n.code in ("invalid_prediction", "inference_error")
                     for n in result.diagnostics)
    skip_uniform = result.status == Status.UNCHANGED and result.method != "segmentation"
    if not unreliable and (result.method is None or skip_uniform):
        if image.min() == image.max():
            if copy and result.image is not None:
                return replace(result, image=result.image.copy())
            return result
    if result.bounds is None:
        return replace(result, status=Status.NEEDS_REVIEW, bounds=full, image=None,
                       diagnostics=result.diagnostics + (Diagnostic("missing_document"),))

    scale = min(1., 640 / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    paper, strokes = _regions(gray)
    reasons = []
    if unreliable:
        reasons.append(Diagnostic("unreliable_prediction"))

    base = np.array(result.bounds, dtype=float)
    factor = np.tile([w / size[0], h / size[1]], 2)
    short = min(w, h)
    document = _union(paper) * factor if paper else base
    combined = _union([base, document])
    if extra_boxes:
        reasons.append(Diagnostic("multiple_predictions", str(len(extra_boxes) + 1)))
        for box in extra_boxes:
            if len(box) == 4 and np.isfinite(box).all() and box[0] < box[2] and box[1] < box[3]:
                combined = _union([combined, np.clip(box, 0, [w, h, w, h])])
    if not paper:
        reasons.append(Diagnostic("uncertain_background"))
    elif len(paper) > 1:
        reasons.append(Diagnostic("multiple_regions", str(len(paper))))
    if strokes:
        ink = _union(strokes) * factor
        overflow = np.maximum(base[:2] - ink[:2], ink[2:] - base[2:])
        if max(overflow) > .015 * short:
            reasons.append(Diagnostic("possible_text_outside"))
        combined = _union([combined, ink])

    gaps = np.r_[combined[:2], [w, h] - combined[2:]]
    if min(gaps) < .035 * short:
        reasons.append(Diagnostic("frame_edge"))
    # A generous existing heuristic crop may already contain the whole sheet.
    clearance = np.r_[document[:2] - base[:2], base[2:] - document[2:]]
    contained = (min(clearance) >= .01 * short and np.array_equal(base, combined)
                 and result.method not in ("pose", "bbox", "neural", "segmentation"))
    if not contained and _iou(base, document) < .75:
        reasons.append(Diagnostic("detector_disagreement"))

    if not paper:
        bounds = full
    elif contained:
        bounds = result.bounds
    else:
        # Increase each side independently. Never shrink the primary crop.
        margin = .01 * short + np.minimum(.25 * np.abs(base - document), .04 * short)
        remaining = gaps - margin
        remaining[remaining < .11 * short] = 0
        left, top, right, bottom = map(math.floor, remaining)
        bounds = left, top, w - right, h - bottom

    if reasons:
        return replace(result, status=Status.NEEDS_REVIEW, bounds=bounds, image=None,
                       diagnostics=result.diagnostics + tuple(reasons))
    x0, y0, x1, y1 = bounds
    output = image[y0:y1, x0:x1]
    return replace(result, status=Status.UNCHANGED if bounds == full else Status.CROPPED,
                   bounds=bounds, image=output.copy() if copy else output)
