"""File safeguards shared by the desktop and batch entry points."""
import os
import shutil
import tempfile
from pathlib import Path

import cv2

from contentsonly.results import Result, Status


def images(folder, extensions):
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory unavailable: {root}")
    return sorted(p for p in root.iterdir()
                  if p.suffix.lower() in extensions and p.is_file())


class ExistingOutput(FileExistsError):
    """Only conflicts with an existing derivative count as skipped."""


def check_target(target, originals, overwrite):
    target = Path(target)
    if target.is_symlink() or target.resolve() in originals:
        raise ValueError(f"Cannot replace source or symlink: {target}")
    if target.exists():
        if not target.is_file() or target.stat().st_nlink > 1:
            raise ValueError(f"Unsafe target: {target}")
        if not overwrite:
            raise ExistingOutput(f"File already exists: {target}")


def publish(target, originals, overwrite, write, *, before_publish=None):
    """Stage alongside the destination. Never open a destination for writing."""
    target = Path(target)
    check_target(target, originals, overwrite)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix,
                                     delete=False) as handle:
        temp = Path(handle.name)
    try:
        write(temp)
        if not temp.stat().st_size:
            raise OSError(f"Empty output: {target}")
        if before_publish is not None:
            before_publish(temp)
        check_target(target, originals, overwrite)
        if overwrite:
            os.replace(temp, target)
        else:
            # Atomic no-clobber publication, even if a competing writer wins.
            try:
                os.link(temp, target)
            except FileExistsError as exc:
                raise ExistingOutput(f"File already exists: {target}") from exc
            except OSError as exc:
                raise OSError(f"Safe publication requires hard links for {target}: {exc}") from exc
    finally:
        temp.unlink(missing_ok=True)


def encoding_params(target, quality):
    return [cv2.IMWRITE_JPEG_QUALITY, quality] if target.suffix.lower() in {".jpg", ".jpeg"} else []


def save_image(target, image, quality, originals, overwrite=False, *, before_publish=None):
    def write(temp):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality] if temp.suffix.lower() in {".jpg", ".jpeg"} else []
        if os.name == "nt" and not str(temp).isascii():
            ok, data = cv2.imencode(temp.suffix, image, params)
            if ok:
                temp.write_bytes(data.tobytes())
                return
            raise OSError(f"Cannot encode {target}")
        if not cv2.imwrite(str(temp), image, params):
            raise OSError(f"Cannot write image: {target}")

    publish(target, originals, overwrite, write, before_publish=before_publish)


def read_image(path):
    """Keep OpenCV file access for ASCII paths and decode Unicode paths from bytes."""
    if not str(path).isascii():
        from .files import decode
        return decode(Path(path))
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Cannot read image: {path}")
    return image


def run_batch(files, output, transform, quality, overwrite, progress):
    """Transform returns a Result, an array or None for a miss. Copy non-JPEGs in copy mode."""
    if not files:
        raise ValueError("Нет подходящих изображений во входной папке")
    originals = {p.resolve() for p in files}
    stats = dict(total=len(files), processed=0, failed=0, skipped=0, needs_review=0, review=[], issues=[])
    for index, source in enumerate(files, 1):
        target = Path(output) / source.name
        reason = None
        try:
            check_target(target, originals, overwrite)
            if transform is None and source.suffix.lower() not in {".jpg", ".jpeg"}:
                publish(target, originals, overwrite, lambda temp: shutil.copy2(source, temp))
                status = "processed"
            else:
                image = read_image(source)
                result = transform(image, str(source)) if transform else image
                if isinstance(result, Result) and result.model:
                    if result.runtime:
                        runtimes = stats.setdefault("runtimes", {})
                        runtimes[result.runtime] = runtimes.get(result.runtime, 0) + 1
                    counts = stats.setdefault("models", {})
                    counts[result.model] = counts.get(result.model, 0) + 1
                    for note in result.diagnostics:
                        if note.code in ("model_unavailable", "model_miss", "inference_error"):
                            stats.setdefault("fallbacks", []).append({
                                "file": source.name, "model": result.model,
                                "code": note.code, "message": note.message,
                            })
                if isinstance(result, Result) and result.status == Status.NEEDS_REVIEW:
                    stats["review"].append({
                        "path": str(source.absolute()), "bounds": result.bounds,
                        "source_size": result.source_size, "model": result.model,
                        "reasons": [note.code for note in result.diagnostics],
                    })
                    status = "needs_review"
                else:
                    if isinstance(result, Result):
                        if result.status == Status.FAILED:
                            raise ValueError(str(result.diagnostics))
                        result = result.image
                    if result is None:
                        reason = "Документ не найден, файл не записан"
                    elif transform is not None and result.shape[:2] == image.shape[:2]:
                        reason = "Рамка охватывает весь кадр, файл не записан"
                    else:
                        save_image(target, result, quality, originals, overwrite)
                    status = "skipped" if reason else "processed"
        except ExistingOutput as exc:
            status, reason = "skipped", str(exc)
        except Exception as exc:
            status, reason = "failed", f"{type(exc).__name__}: {exc}"
        stats[status] += 1
        if reason:
            stats["issues"].append({"file": source.name, "status": status, "reason": reason})
        if progress:
            progress(index, len(files), source.name)
    return stats


def read_frame(path, errors):
    try:
        return read_image(path)
    except Exception as exc:
        errors.append(f"{Path(path).name}: {exc}")
        return None


def save_result(target: Path, image, source: Path | None, quality: int, *, before_publish=None) -> Path:
    """Apply the shared no-clobber publication rules to a public result."""
    from contentsonly.exceptions import OutputConflict, WriteError

    try:
        originals = {source} if source else set()
        if target.is_symlink() or target.resolve() in originals or target.exists():
            raise OutputConflict(str(target))
        save_image(target, image, quality, originals, before_publish=before_publish)
    except OutputConflict:
        raise
    except FileExistsError as exc:
        raise OutputConflict(str(target)) from exc
    except (OSError, ValueError, cv2.error) as exc:
        raise WriteError(f"Cannot save {target}: {exc}") from exc
    return target
