"""Private storage for sessions created by the Archive client."""

import re
import sys
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QSettings, QStandardPaths

from contentsonly import OutputConflict, Session

from .archive_zip import remove_snapshot


def desktop_settings() -> QSettings:
    """Keep portable preferences and review drafts next to the executable."""
    if getattr(sys, "frozen", False):
        root = session_directory().parent
        file = root / "settings.ini"
        if (
            root.resolve() != root
            or file.is_symlink()
            or (file.exists() and file.stat().st_nlink != 1)
        ):
            raise OutputConflict("Session directory redirected")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        settings = QSettings(str(file), QSettings.IniFormat)
        if not settings.isWritable():
            raise OSError("Extract ContentsOnly to a writable folder.")
        return settings
    return QSettings("ContentsOnly", "Archive")


def session_directory() -> Path:
    """Keep the storage policy separate from the desktop workflow."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "data" / "sessions"
    base = QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)
    if not Path(base).is_absolute():
        raise OSError("Session storage unavailable")
    return Path(base).resolve() / "ContentsOnly" / "Archive" / "sessions"


def new_session_path() -> Path:
    root = session_directory()
    if root.resolve() != root:
        raise OutputConflict("Session directory redirected")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root / (uuid4().hex + ".db")


def managed(path: Path) -> bool:
    return path.parent == session_directory() and bool(re.fullmatch(r"[a-f0-9]{32}\.db", path.name))


def delete_session(path: Path, identity: list[str], *, progress=None) -> str:
    """Delete only the selected, verified GUI session. Never follow a history redirect."""
    if not managed(path) or path.resolve() != path or path.is_symlink():
        raise OutputConflict("Session directory redirected")
    if (
        not isinstance(identity, list)
        or len(identity) != 3
        or not re.fullmatch("[a-f0-9]{32}", str(identity[0]))
    ):
        raise OutputConflict("replaced")
    try:
        original = path.stat()
    except FileNotFoundError:
        return identity[0]
    with Session(path) as session:
        if [session.id, str(session.source), str(session.destination)] != identity:
            raise OutputConflict("replaced")
    # SQLite must close before unlinking on Windows.
    current = path.lstat()
    if (current.st_dev, current.st_ino, current.st_nlink) != (original.st_dev, original.st_ino, 1):
        raise OutputConflict("replaced")
    if any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal", "-shm")):
        raise OutputConflict("Session in use")
    if session.source == path.with_suffix(".input"):
        remove_snapshot(session.source, progress)
    path.unlink()
    return identity[0]
