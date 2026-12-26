"""Versioned processing reports. Only metadata leaves the processing API."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from time import monotonic

from .config import ProcessorConfig
from .exceptions import OutputConflict, WriteError
from .io.files import EXTENSIONS
from .io.safe_output import publish
from .results import FileAction, FileRecord, Status


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode(document: dict) -> str:
    """Serialize strict JSON, stripping terminal formatting from external errors."""
    text = json.dumps(document, allow_nan=False, ensure_ascii=False, indent=2)
    return re.sub(r"(?<!\\)\\u001b\[[0-9;]*[a-zA-Z]", "", text) + "\n"


def item_data(item: FileRecord) -> dict:
    confidence = item.confidence
    return {
        "source": str(item.source),
        "output": str(item.output) if item.output else None,
        "source_size": item.source_size,
        "status": item.status.value if item.status else None,
        "action": item.action.value,
        "bounds": item.bounds,
        "model": item.model,
        "model_version": item.version,
        "device": item.device,
        "runtime": item.runtime,
        "confidence": float(confidence) if confidence is not None and math.isfinite(confidence) else None,
        "diagnostics": [asdict(note) for note in item.diagnostics],
        "review_reasons": item.review_reasons,
        "fallbacks": [asdict(note) for note in item.fallbacks],
    }


def summarize(items: list[FileRecord]) -> dict:
    """Count image decisions separately from successful publication."""
    statuses = Counter(item.status for item in items)
    actions = Counter(item.action for item in items)
    return {
        "total": len(items),
        "cropped": statuses[Status.CROPPED],
        "unchanged": statuses[Status.UNCHANGED],
        "not_found": statuses[Status.NOT_FOUND],
        "needs_review": statuses[Status.NEEDS_REVIEW],
        "failed": actions[FileAction.FAILED],
        "saved": actions[FileAction.SAVED],
        "skipped": actions[FileAction.SKIPPED],
        "conflicts": actions[FileAction.CONFLICT],
        "runtimes": dict(Counter(item.runtime for item in items if item.runtime)),
        "models": dict(Counter(item.model for item in items if item.model)),
        "fallbacks": dict(Counter(note.message or note.code for item in items for note in item.fallbacks)),
    }


def decision_code(items: list[FileRecord]) -> int:
    """Prefer processing errors over conflicts, then review requests."""
    summary = summarize(items)
    if summary["failed"]:
        if summary["failed"] < len(items):
            return 5
        return 1 if any(i.status == Status.FAILED for i in items) else 3
    if summary["conflicts"]:
        return 7
    return 6 if summary["needs_review"] else 0


class Report:
    """Collect completed records even when traversal is interrupted."""

    def __init__(self, command: str, version: str, config: ProcessorConfig,
                 source: Path, output: Path | None):
        self.start = monotonic()
        self.items: list[FileRecord] = []
        settings = asdict(config)
        if config.model_dir is not None:
            settings["model_dir"] = str(config.model_dir)
        self.header = {
            "schema_version": 1,
            "contentsonly_version": version,
            "command": command,
            "started_at": utc_now(),
            "configuration": {**settings, "source": str(source), "output": str(output) if output else None},
        }

    def finish(self, completed: bool, code: int, error: str | None) -> dict:
        return {
            **self.header,
            "finished_at": utc_now(),
            "duration_seconds": monotonic() - self.start,
            "completed": completed,
            "exit_code": code,
            "error": error,
            "summary": summarize(self.items),
            "items": [item_data(item) for item in self.items],
        }


def check_report(path: Path, source: Path, output: Path | None) -> None:
    """Refuse collisions before inference and again at publication."""
    path = path.absolute()
    if path.exists() or path.is_symlink() or any(
        parent.is_symlink() or parent.is_junction() for parent in path.parents
    ):
        raise OutputConflict(f"Report exists or uses a link: {path}")
    resolved = path.resolve()
    if resolved == source.resolve() or (output and resolved == output.resolve()):
        raise OutputConflict(f"Conflicting report path: {path}")
    if not source.is_dir() and source.resolve() in resolved.parents:
        raise OutputConflict(f"Report conflicts with input: {path}")
    if output and (resolved in output.resolve().parents or
                   (not source.is_dir() and output.resolve() in resolved.parents)):
        raise OutputConflict(f"Report conflicts with output: {path}")
    if output and source.is_dir() and resolved.is_relative_to(output.resolve()):
        first = resolved.relative_to(output.resolve()).parts[0]
        if Path(first).suffix.lower() in EXTENSIONS:
            raise OutputConflict(f"Report conflicts with a batch output: {path}")
    if path.suffix.lower() in EXTENSIONS | {".pt", ".onnx", ".safetensors"}:
        raise OutputConflict(f"Report cannot use an image or model extension: {path}")
    if any(p.exists() and not p.is_dir() for p in path.parents):
        raise WriteError(f"Invalid report directory: {path.parent}")


def save_report(path: Path, document: dict, source: Path, output: Path | None) -> None:
    check_report(path, source, output)
    data = encode(document).encode("utf-8")
    try:
        publish(path, {source.resolve()}, False, lambda temp: temp.write_bytes(data))
    except (FileExistsError, ValueError) as exc:
        raise OutputConflict(str(exc)) from exc
    except OSError as exc:
        raise WriteError(f"Cannot publish report {path}: {exc}") from exc
