# ContentsOnly Python API

ContentsOnly detects paper in document photographs and proposes an axis-aligned crop. Processing runs locally. The package contains no trained weights. The tested interpreter is CPython 3.14 on Linux.

## Install from a checkout

Use a virtual environment. Choose one installation from the project root.

```bash
python -m pip install .
python -m pip install -e .
python -m pip install ".[ml]"
python -m pip install ".[gui]"
python -m pip install ".[full]"
```

The base package uses NumPy and OpenCV. The ML extra adds torch, torchvision and Ultralytics. The desktop extra adds PySide6 Essentials (Qt Widgets) and requires a display. Run the [desktop client](archive.md) with `contentsonly gui`. Use `.[dev]` for test and build dependencies. The GUI and ML stack are optional for classical processing.

## Process a file

```python
from contentsonly import Processor, Status

processor = Processor(model="auto", device="cpu")
result = processor.process_file("document.jpg")
print(result.model, result.version, result.device, result.fallbacks)
if result.needs_review:
    print(result.bounds, result.review_reasons)
elif result.status == Status.CROPPED:
    result.save("cropped.png")
else:
    print(result.status, result.diagnostics)
```

Reuse the instance for sequential calls. Concurrent use is unsupported. Models load on first use and are cached, including load failures. Recreate the processor after changing files. The constructor also accepts keyword-only `model_dir=None`, `strict=False`, `safe=True` and `jpeg_quality=95` (1–100). For reusable options use `Processor.from_config(ProcessorConfig(...))` with the same fields.

## Arrays and coordinates

```python
import numpy as np
from contentsonly import Processor

image = np.zeros((480, 640, 3), dtype=np.uint8)
image[100:380, 160:480] = 220
result = Processor(model="heuristics").process(image)
if result.image is not None:
    print(result.map_to_source(0, 0), result.image.shape)
```

- Supply a nonempty H × W × 3 uint8 BGR array in display orientation. Convert RGB with `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`. Arrays have no EXIF handling. File reads use OpenCV color decoding with supported EXIF orientation applied. Multi-page inputs use the first raster only.
- Inputs are left intact. Output pixels are independent BGR arrays. Neither processing method publishes images. `save(path)` encodes by extension, creates parent directories and refuses existing targets, links, sources and withheld results. It does not copy source metadata.
- `source_size` is (width, height). Points are (x, y) from the top left of the oriented decoded input. `bounds` is (left, top, right, bottom) with right and bottom excluded, equivalent to `image[top:bottom, left:right]`. A review rectangle is only a proposal. `map_to_source(x, y)` adds the crop origin and requires bounds. It does not undo EXIF rotation.
- `corners` describes the primary proposal. For segmentation it encloses all accepted outlines. `detection` holds the adapter result. `mask` and `contours` expose its full-resolution binary mask and source polygons without another inference. Missing masks are None and missing outlines are an empty tuple. `confidence` is optional and model-specific.
- `status` distinguishes `cropped`, `unchanged` (full frame), `not_found`, `needs_review` and `failed`. Only the first two provide publishable pixels. `safe=False` bypasses protective review and margins beyond the basic crop. Leave protection enabled for archival work.

## Batch processing

```python
from contentsonly import Processor

processor = Processor()
report = processor.process_folder(
    source="originals",
    destination="processed",
    progress=lambda current, total, path: print(current, total, path.name),
)
print(report.saved, report.failed)
for entry in report.review:
    print(entry.source, entry.bounds, entry.review_reasons)
```

Omit the destination for a read-only pass. Direct children with JPG, JPEG, PNG, BMP, TIF or TIFF extensions are processed in name order. The callback runs after each entry, with a one-based index. Exceptions from the callback propagate. `report.items` holds metadata only. Each record has an independent file action (`saved`, `not_requested`, `withheld`, `skipped`, `conflict`, `failed`). Unchanged and missing documents are skipped. Existing outputs are conflicts and are checked before inference. A file that never reached processing has no image status. Individual read and write errors are recorded and the batch continues.

## Models and failures

`processor.available_detectors()` lists manifests whose files exist. The loader checks SHA-256 before use. On CPU an installed `seg62-onnx` graph takes priority, followed by PyTorch Seg62, YOLO Pose and CPU heuristics. Install `contentsonly[onnx]` for CPU inference and check `result.runtime` for the backend used. Explicit IDs are `seg62-onnx`, `seg62`, `pose`, `heuristics` and registered local IDs. Explicit ML selection falls back to heuristics unless `strict=True`. Strict mode requires a specific ID. An unavailable or failing strict model raises `ModelError` and stops a batch. A normal detection miss remains an image decision. ML accepts `cpu` or `cuda` with a suitable runtime.

Use one trusted directory. An explicit `model_dir` takes precedence over an absolute `CONTENTSONLY_MODEL_DIR`, then `~/.contentsonly/models`, followed by an optional `sys.prefix/share/contentsonly/models/seg62.onnx`. Without any of these installations a source checkout uses its own `.contentsonly-models` and the original pose file in `models`. No implicit search starts in the working directory. Supply `seg62.onnx` for ONNX Runtime. Supply both `pilot44.pt` and `seg62.pt` together for Seg62, or `doc_detector.pt` for Pose. A directory can also contain compatible JSON manifests. Only load trusted checkpoints. File integrity alone does not establish trust.

`diagnostics` includes codes and messages. `fallbacks` records detector switches. Invalid settings raise `ConfigurationError`, malformed arrays raise `InputError`, and file operations raise `ReadError`, `WriteError` or its subtype `OutputConflict`. All derive from `ContentsOnlyError`. Unexpected processing errors return a failed result with diagnostics. The library does not configure the root logger or open GUI dialogs.

## Optional persistent processing

```python
from contentsonly import Profiles, Session

settings = Profiles().resolve(model="heuristics", strict=False)
with Session.create("work.db", "originals", "processed", settings) as work:
    report = work.resume(on_item=lambda item: print(item.source, item.action))

with Session("work.db") as work:
    report = work.resume()
    ids = {row["name"]: row["id"] for row in work.info()["files"]}
    for item in report.review:
        print(ids[item.source.name], item.bounds, item.review_reasons)
```

After inspection, call `work.confirm(file_id, bounds)` inside the context with the approved half-open rectangle, or `work.confirm(file_id)` to save the full frame. JPEG outputs use the session JPEG quality even for full frames. Other full-frame formats are copied byte for byte. The database retains the proposal and decision. The callback receives all reconciled records, including previously saved results. Exit the context to release the lock.

Use `work.reopen(file_id, expected_sha)` to return a saved manual or
automatic crop to review. Pass the previously recorded `output_sha256`
from `work.info()["files"]`. A verified result moves into a private
backup folder. Pass `None` only for a skipped input without an output.

`work.export_zip("selection.zip", file_ids={file_id})` exports a nonempty
set of session IDs. Omit `file_ids` for the whole session. Explicitly set
`include_originals=True` to include unreviewed originals. Existing ZIP
files are never replaced.

Plain `Processor()` reads no TOML and creates no database. Use `Processor.from_config(Profiles().resolve("book"))` to opt in. `Calibration.capture(config)` extracts the active classical detector statistics. `Profiles().save("book", settings)` creates a named profile without changing existing entries. See [CLI configuration](cli.md#local-sessions-and-profiles).
