"""Private, flat snapshots of ZIP inputs for desktop sessions."""

import hashlib
import json
import os
import shutil
import stat
import unicodedata
import zipfile
import zlib
from pathlib import Path

from contentsonly import OutputConflict
from contentsonly.io.files import EXTENSIONS

MARKER = ".contentsonly.json"
MAX_IMAGES = 100_000
MAX_IMAGE = 512 * 1024**2
MAX_TOTAL = 32 * 1024**3


def is_zip(path: Path) -> bool:
    return path.suffix.lower() == ".zip" and path.is_file()


def _entries(archive, budget):
    entries = []
    used = {}
    for entry in archive.infolist():
        parts = entry.orig_filename.replace("\\", "/").rstrip("/").split("/")
        kind = stat.S_IFMT(entry.external_attr >> 16)
        if (any(p in ("", ".", "..") or ":" in p or "\0" in p for p in parts)
                or kind not in (0, stat.S_IFDIR if entry.is_dir() else stat.S_IFREG)):
            raise ValueError("Unsafe ZIP")
        base = Path(parts[-1])
        if (entry.is_dir() or "__MACOSX" in parts or base.name.startswith("._")
                or base.suffix.lower() not in EXTENSIONS):
            continue
        if entry.flag_bits & 1 or (os.name == "nt" and os.path.isreserved(base.name)):
            raise ValueError("Unsafe ZIP")
        budget -= entry.file_size
        if budget < 0 or entry.file_size > MAX_IMAGE or len(entries) >= MAX_IMAGES:
            raise ValueError("ZIP limit")
        key = unicodedata.normalize("NFC", base.name).casefold()
        number = used.get(key, 1)
        name = base.name
        candidate = key
        while candidate in used:
            number += 1
            name = f"{base.stem}_{number}{base.suffix}"
            candidate = unicodedata.normalize("NFC", name).casefold()
        used[key] = number
        used[candidate] = 1
        entries.append((entry, name))
    if not entries:
        raise ValueError("Empty ZIP")
    return entries


def extract(path: Path, origin: Path, advance, cancelled) -> Path:
    """Stream images to a new directory without trusting archive paths."""
    root = path.with_suffix(".input")
    root.mkdir(mode=0o700)
    created = []
    try:
        budget = min(MAX_TOTAL, shutil.disk_usage(root).free - 64 * 1024**2)
        hashes = {}
        with zipfile.ZipFile(origin) as archive:
            entries = _entries(archive, budget)
            for index, (entry, name) in enumerate(entries):
                advance(index, len(entries), name)
                target = root / name
                digest = hashlib.sha256()
                with archive.open(entry) as source, target.open("xb") as output:
                    created.append(target)
                    while chunk := source.read(1024**2):
                        if cancelled():
                            raise InterruptedError("stopped")
                        digest.update(chunk)
                        output.write(chunk)
                    if output.tell() != entry.file_size:
                        raise ValueError("Invalid ZIP")
                hashes[name] = digest.hexdigest()
        with (root / MARKER).open("x", encoding="utf-8") as marker:
            created.append(root / MARKER)
            json.dump(hashes, marker)
        advance(len(entries), len(entries), name)
        return root
    except BaseException as exc:
        for file in created:
            file.unlink(missing_ok=True)
        root.rmdir()
        if isinstance(exc, (zipfile.BadZipFile, NotImplementedError, zlib.error, EOFError)):
            raise ValueError("Invalid ZIP") from exc
        raise


def snapshot_files(root: Path, progress) -> list[Path]:
    """Only allow removal of unmodified private copies, never user additions."""
    marker = root / MARKER
    if root.resolve() != root or root.is_symlink() or marker.is_symlink():
        raise OutputConflict("replaced")
    if not marker.is_file() or marker.stat().st_nlink != 1:
        raise OutputConflict("replaced")
    hashes = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(hashes, dict):
        raise OutputConflict("replaced")
    files = list(root.iterdir())
    for index, file in enumerate(files, 1):
        if progress:
            progress(index, len(files))
        if file.is_symlink() or not file.is_file() or file.stat().st_nlink != 1:
            raise OutputConflict("replaced")
        if file != marker:
            if file.suffix.lower() not in EXTENSIONS or file.name not in hashes:
                raise OutputConflict("Snapshot changed")
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != hashes.get(file.name):
                    raise OutputConflict("Snapshot changed")
    return [file for file in files if file != marker] + [marker]


def remove_snapshot(root: Path, progress=None) -> None:
    files = snapshot_files(root, progress)
    if progress:
        progress(len(files), len(files))
    for file in files:
        file.unlink()
    root.rmdir()
