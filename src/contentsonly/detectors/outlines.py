"""Paper mask geometry in source pixels."""
import cv2
import numpy as np

from contentsonly.results import Detection, Diagnostic


def validate_ring(points):
    """Reject collapsed, folded and self-intersecting polygons from approxPolyDP."""
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])

    if len(points) < 3 or cv2.contourArea(np.asarray(points, np.float32)) < 4:
        raise ValueError("Degenerate outline")
    edges = list(zip(points, points[1:] + points[:1]))
    for i, (p, q) in enumerate(edges):
        r = edges[(i+1) % len(edges)][1]
        if p == q or (cross(p, q, r) == 0 and sum((q[k]-p[k])*(r[k]-q[k]) for k in (0, 1)) < 0):
            raise ValueError("Folded edge")
        for j in range(i+2, len(edges)):
            if not i and j == len(edges)-1:
                continue
            u, v = edges[j]
            overlap = all(max(min(p[k], q[k]), min(u[k], v[k])) <=
                          min(max(p[k], q[k]), max(u[k], v[k])) for k in (0, 1))
            if overlap and cross(p, q, u) * cross(p, q, v) <= 0 and cross(u, v, p) * cross(u, v, q) <= 0:
                raise ValueError("Intersecting outline")


def outline(mask):
    h, w = mask.shape
    paths = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < .001*w*h:
            continue
        path = cv2.approxPolyDP(contour, .004*min(h, w), True).reshape(-1, 2)
        validate_ring(path.tolist())
        paths.append(path)
    if not paths:
        raise ValueError("Empty paper mask")
    return tuple(paths)


def paper_detection(mask, score=None):
    """Build a joint half-open envelope from all valid paper outlines."""
    try:
        paths = outline(mask)
    except ValueError as exc:
        return Detection(None, "segmentation", (Diagnostic("invalid_prediction", str(exc)),), mask=mask)
    a, b, width, height = cv2.boundingRect(np.concatenate(paths))
    u, v = a + width, b + height
    rect = np.array([[a, b], [u, b], [u, v], [a, v]], np.int32).reshape(4, 1, 2)
    boxes = tuple((*p.min(axis=0).tolist(), *p.max(axis=0).tolist()) for p in paths[1:])
    return Detection(rect, "segmentation", extra_boxes=boxes, contours=paths, mask=mask, confidence=score)
