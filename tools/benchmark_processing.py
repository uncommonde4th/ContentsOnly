"""Run from the checkout with python -m tools.benchmark_processing --repeat 20."""
import argparse
import contextlib
import hashlib
import io
import json
import platform
import sys
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import cv2
import numpy as np

if __name__ == "__main__" and find_spec("contentsonly") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contentsonly.gui.calibration import CalibrationConfig
with contextlib.redirect_stdout(sys.stderr):
    from contentsonly.image_processor import CalibratedImageProcessor


def cases():
    for name, points, paper in [
        ("page", [(160, 100), (480, 100), (480, 380), (160, 380)], 224),
        ("skew", [(170, 80), (505, 135), (445, 392), (115, 337)], 224),
        ("faint", [(195, 55), (430, 55), (430, 425), (195, 425)], 47),
        ("edge", [(0, 0), (400, 0), (400, 360), (0, 360)], 224),
        ("blank", None, 0),
    ]:
        image = np.full((480, 640, 3), 36, np.uint8)
        if points:
            cv2.fillConvexPoly(image, np.array(points, np.int32), (paper,) * 3)
            for y in range(150, 320, 18):
                image[y:y + 2, 220:396] = 40
        yield name, image, points
        if name == "page":
            yield "large", cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), np.array(points) * 3


def variants(seed=1729):
    """Fixed-seed illumination, rotation, contrast and sensor noise."""
    rng = np.random.default_rng(seed)
    for i in range(16):
        bg = int(rng.integers(10, 241))
        pixels = np.full((300, 400), bg, np.int16)
        box = cv2.boxPoints(((200, 150), (145, 210), i * 6.0)).astype(np.int32)
        cv2.fillConvexPoly(pixels, box, 235 if i % 2 else 32)
        pixels += rng.integers(-9, 10, size=pixels.shape, dtype=np.int16)
        pixels += np.linspace(-25, 25, 400, dtype=np.int16)
        yield cv2.cvtColor(pixels.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def processor():
    # The original constructor loaded weights eagerly. Keep the same harness
    # runnable against the baseline checkout without loading any model.
    obj = CalibratedImageProcessor.__new__(CalibratedImageProcessor)
    obj.calibration_config = CalibrationConfig()
    obj.neural_detector = SimpleNamespace(is_available=False)
    return obj


def snapshot(obj, image):
    contour = obj.find_document_auto(image)
    crop = obj.crop_with_calibration(image)
    return {
        "contour": None if contour is None else contour.reshape(4, 2).tolist(),
        "shape": None if crop is None else list(crop.shape),
        "sha256": None if crop is None else hashlib.sha256(crop.tobytes()).hexdigest(),
    }


def measure(fn, repeat, loops=1):
    for _ in range(3):
        fn()
    elapsed = []
    for _ in range(repeat):
        start = perf_counter_ns()
        for _ in range(loops):
            fn()
        elapsed.append((perf_counter_ns() - start) / loops / 1e6)
    return dict(zip(("median_ms", "p95_ms"), np.percentile(elapsed, [50, 95]).tolist()))


def benchmark(repeat):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    obj = processor()
    results = {}
    for name, image, points in cases():
        record = snapshot(obj, image)
        record["detect"] = measure(lambda: obj.find_document_auto(image), repeat)
        record["pipeline"] = measure(lambda: obj.crop_with_calibration(image), repeat)
        if points is not None:
            quad = np.array(points, np.float32)
            record["crop"] = measure(lambda: obj.rectangular_crop(image, quad), repeat, 100)
        if name == "blank":
            record["edges"] = measure(lambda: obj._find_by_edges(image), repeat)
        results[name] = record
    _, sample, corners = next(cases())
    np.random.seed(1729)
    obj.calibration_config.analyze_calibration_image(sample, corners)
    calibrated = snapshot(obj, sample)
    calibrated["pipeline"] = measure(lambda: obj.crop_with_calibration(sample), repeat)
    results["calibrated"] = calibrated
    checks = [snapshot(obj, image) for image in variants()]
    return dict(variants=checks, seed=1729, python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                threads=cv2.getNumThreads(), repeat=repeat, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    with contextlib.redirect_stdout(io.StringIO()):
        data = benchmark(args.repeat)
    print(json.dumps(data, indent=2))
