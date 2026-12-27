"""Decode oriented rasters and retain only batch metadata."""
from collections.abc import Callable
from dataclasses import replace
import hashlib
from pathlib import Path

import cv2
import numpy as np

from ..exceptions import OutputConflict, ReadError, WriteError
from ..results import BatchReport, Diagnostic, FileAction, FileRecord, Result, Status
from .safe_output import images

Progress = Callable[[int, int, Path], None]
EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})


def decode(path: Path, *, expected_sha: str | None = None) -> np.ndarray:
    """Decode an oriented color image, optionally verifying the exact input bytes."""
    try:
        data = np.frombuffer(path.read_bytes(), np.uint8)
        if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
            raise ReadError(f"Source changed: {path}")
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except ReadError:
        raise
    except (OSError, cv2.error) as exc:
        raise ReadError(f"Cannot read {path}: {exc}") from exc
    if image is None:
        raise ReadError(f"Cannot decode {path}")
    return image


def process_entry(source: Path, target: Path | None, process: Callable[[Path], Result],
                  *, before_publish=None) -> FileRecord:
    """Record a single decision using the same publication policy as a folder."""
    if target is not None and (target.is_symlink() or target.exists()):
        return FileRecord(source, FileAction.CONFLICT, diagnostics=(Diagnostic("output_conflict", str(target)),))
    try:
        result = process(source)
    except ReadError as exc:
        return FileRecord(source, FileAction.FAILED, diagnostics=(Diagnostic("read_error", str(exc)),))

    record = FileRecord(source, FileAction.SKIPPED, result.status, source_size=result.source_size,
                        bounds=result.bounds, diagnostics=result.diagnostics, model=result.model,
                        version=result.version, device=result.device, confidence=result.confidence,
                        runtime=result.runtime)
    if result.needs_review:
        return replace(record, action=FileAction.WITHHELD)
    if result.status == Status.FAILED:
        return replace(record, action=FileAction.FAILED)
    if result.status != Status.CROPPED:
        return record
    if target is None:
        return replace(record, action=FileAction.NOT_REQUESTED)
    try:
        saved = replace(record, action=FileAction.SAVED, output=target)
        if before_publish is None:
            result.save(target)
        else:
            from .safe_output import save_result
            if result.image is None:
                raise WriteError("Missing crop pixels")
            save_result(target, result.image, source.resolve(), result._jpeg_quality,
                        before_publish=lambda temp: before_publish(saved, temp))
        return saved
    except WriteError as exc:
        conflict = isinstance(exc, OutputConflict)
        action = FileAction.CONFLICT if conflict else FileAction.FAILED
        code = "output_conflict" if conflict else "write_error"
        return replace(record, action=action, diagnostics=record.diagnostics + (Diagnostic(code, str(exc)),))


def process_directory(source: Path, destination: Path | None, process: Callable[[Path], Result],
                      progress: Progress | None,
                      on_item: Callable[[FileRecord], None] | None = None) -> BatchReport:
    """Visit direct children in name order. Model and callback errors propagate."""
    try:
        files = images(source, EXTENSIONS)
    except OSError as exc:
        raise ReadError(f"Cannot list {source}: {exc}") from exc
    if destination is not None and source.resolve() == destination.resolve():
        raise OutputConflict("Input and output directories must differ")

    def visit(path):
        target = destination / path.name if destination is not None else None
        return process_entry(path, target, process)

    return process_paths(files, visit, progress, on_item)


def process_paths(files: list[Path], visit: Callable[[Path], FileRecord],
                  progress: Progress | None, on_item: Callable[[FileRecord], None] | None) -> BatchReport:
    """Commit each decision before reporting progress."""
    records = []
    for index, path in enumerate(files, 1):
        try:
            record = visit(path)
        except OSError as exc:
            record = FileRecord(path, FileAction.FAILED, diagnostics=(Diagnostic("file_error", str(exc)),))
        records.append(record)
        if on_item is not None:
            on_item(record)
        if progress is not None:
            progress(index, len(files), path)
    return BatchReport(tuple(records))
