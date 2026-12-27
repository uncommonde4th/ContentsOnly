"""Local, single-writer SQLite sessions for protected folder processing."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import tempfile
from uuid import uuid4

import cv2

from .api import Processor
from .config import ProcessorConfig
from .exceptions import ConfigurationError, ModelError, OutputConflict, ReadError
from .io.files import EXTENSIONS, decode, process_entry, process_paths
from .io.safe_output import encoding_params, images, is_jpeg, publish, save_result
from .reports import item_data, utc_now
from .results import BatchReport, Diagnostic, FileAction, FileRecord, Status


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _recipes(registry, config, snapshot=None):
    keys = [config.model]
    if config.model == "auto":
        keys = [*registry.automatic_keys(config.device, snapshot=snapshot), "heuristics"]
    return json.loads(json.dumps({key: asdict(registry.manifests[key]) for key in keys}))


def _validate(size, bounds):
    if (len(size) != 2 or any(type(n) is not int or n <= 0 for n in size)
            or len(bounds) != 4 or any(type(n) is not int for n in bounds)):
        raise ConfigurationError("Invalid session geometry")
    x, y, right, bottom = bounds
    if not (0 <= x < right <= size[0] and 0 <= y < bottom <= size[1]):
        raise ConfigurationError("Crop outside the source")


def _restore(data: dict, source: Path, target: Path) -> FileRecord:
    status = Status(data["status"]) if data["status"] else None
    action = FileAction(data["action"])
    size = tuple(data["source_size"] or ())
    bounds = tuple(data["bounds"] or ())
    if bounds or status == Status.NEEDS_REVIEW:
        _validate(size, bounds)
    return FileRecord(source, action, status, target if action == FileAction.SAVED else None,
                      size or None, bounds or None, tuple(Diagnostic(**d) for d in data["diagnostics"]),
                      data["model"], data["model_version"], data["device"], data["confidence"], data.get("runtime"))


def _problem(source, code, message, *, conflict=False):
    return FileRecord(source, FileAction.CONFLICT if conflict else FileAction.FAILED,
                      diagnostics=(Diagnostic(code, message),))


class _ReadAhead:
    """Overlap a single verified decode with inference. Keep SQLite on its owner thread."""

    def __init__(self, executor, following):
        self.executor = executor
        self.following = following
        self.next_path = self.future = None

    def read(self, source):
        future, self.future = self.future, None
        if future is not None and self.next_path == source:
            image = future.result()
        else:
            image = decode(source)
        if source in self.following:
            path, sha = self.following[source]
            self.next_path = path
            self.future = self.executor.submit(self._load, path, sha)
        return image

    @staticmethod
    def _load(path, sha):
        if path.is_symlink() or not path.is_file():
            raise ReadError(f"Source missing or linked: {path}")
        return decode(path, expected_sha=sha)


class ReviewCache:
    """Bounded, process-local encoded proposals. Never publish without confirmation."""

    def __init__(self, limit=192 * 1024**2):
        self.remaining = limit
        self.entries = {}

    def prepare(self, key, source, quality, bounds, image):
        if self.remaining <= 0:
            return
        x, y, right, bottom = bounds
        try:
            ok, data = cv2.imencode(source.suffix, image[y:bottom, x:right],
                                    encoding_params(source, quality))
        except cv2.error:
            logging.getLogger(__name__).debug("Cannot cache proposal", exc_info=True)
            return
        if ok and data.nbytes <= self.remaining:
            self.entries[key] = (tuple(bounds), data)
            self.remaining -= data.nbytes

    def take(self, key, bounds):
        cached = self.entries.pop(key, None)
        if cached is not None:
            self.remaining += cached[1].nbytes
            if cached[0] == bounds:
                return cached[1]
        return None


class Session:
    """Open a trusted local session. Use a context manager to release its exclusive lock."""

    @classmethod
    def create(cls, path: str | Path, source: str | Path, destination: str | Path,
               config: ProcessorConfig = ProcessorConfig()) -> "Session":
        """Create a new database and inventory the original files without inference."""
        source, destination = Path(source).resolve(), Path(destination).resolve()
        path = Path(path).absolute()
        if path.suffix.lower() not in (".db", ".sqlite", ".sqlite3"):
            raise ConfigurationError("Use a .db, .sqlite or .sqlite3 session path")
        if path.resolve().is_relative_to(destination) and path.resolve() != destination:
            first = path.resolve().relative_to(destination).parts[0]
            if Path(first).suffix.lower() in EXTENSIONS:
                raise OutputConflict("Session path conflicts with an image output")
        if not config.safe:
            raise ConfigurationError("Sessions require safe processing")
        if not source.is_dir():
            raise ReadError(f"Expected an input directory: {source}")
        if (source == destination or (destination.exists() and not destination.is_dir())
                or path.resolve() in (destination, *destination.parents)):
            raise OutputConflict("Invalid or conflicting session output directory")
        registry = Processor.from_config(config).registry
        frozen = replace(config, model_dir=str(registry.directory.resolve()),
                         pose_dir=str(registry.pose_directory.resolve()))
        metadata = dict(id=uuid4().hex, created_at=utc_now(), source=str(source),
                        destination=str(destination), config=asdict(frozen),
                        recipes=_recipes(registry, config))
        if any(Path(str(path) + suffix).exists() or Path(str(path) + suffix).is_symlink()
               for suffix in ("", "-journal", "-wal", "-shm")):
            raise OutputConflict(f"Session already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.touch(exist_ok=False, mode=0o600)
        except FileExistsError as exc:
            raise OutputConflict(str(path)) from exc
        session = cls(path, _create=metadata)
        try:
            session._discover()
            return session
        except BaseException:
            session.close()
            raise

    def __init__(self, path: str | Path, *, _create=None):
        self.path = Path(path).absolute()
        if (self.path.suffix.lower() not in (".db", ".sqlite", ".sqlite3")
                or self.path.is_symlink() or not self.path.is_file() or self.path.stat().st_nlink != 1):
            raise ReadError(f"Unavailable or unsafe session: {path}")
        for suffix in ("-journal", "-wal", "-shm"):
            sidecar = Path(str(self.path) + suffix)
            if sidecar.is_symlink() or (sidecar.exists() and sidecar.stat().st_nlink != 1):
                raise OutputConflict(f"Unsafe SQLite sidecar: {sidecar}")
        try:
            self._db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=0)
        except sqlite3.Error as exc:
            raise ReadError(f"Cannot open session: {exc}") from exc
        self._db.row_factory = sqlite3.Row
        self._processor = None
        self._review_cache = None
        try:
            db = self._db
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.execute("BEGIN EXCLUSIVE")
            if _create:
                db.execute("PRAGMA application_id=1129270867")
                db.execute("PRAGMA user_version=1")
                db.execute("CREATE TABLE session (metadata TEXT NOT NULL)")
                db.execute("INSERT INTO session VALUES (?)", (json.dumps(_create),))
                db.execute("""CREATE TABLE files (
                    name TEXT PRIMARY KEY, id TEXT UNIQUE NOT NULL, sha TEXT,
                    record TEXT, proposal TEXT, intent TEXT, output_sha TEXT, decision TEXT, issue TEXT)""")
            if (db.execute("PRAGMA application_id").fetchone()[0] != 1129270867
                    or db.execute("PRAGMA user_version").fetchone()[0] != 1):
                raise ReadError("Unsupported ContentsOnly session")
            meta = json.loads(db.execute("SELECT metadata FROM session").fetchone()[0])
            self.id, self.created_at = meta["id"], meta["created_at"]
            self.source, self.destination = Path(meta["source"]), Path(meta["destination"])
            self.config = ProcessorConfig(**meta["config"])
            self._recipes = meta["recipes"]
            if (not self.config.safe or self.source == self.destination
                    or not Path(self.config.model_dir).is_absolute() or not Path(self.config.pose_dir).is_absolute()):
                raise ConfigurationError("Invalid session settings")
            self._check_roots()
            db.execute("CREATE TABLE IF NOT EXISTS approvals (id TEXT UNIQUE NOT NULL)")
            db.commit()
        except BaseException as exc:
            self.close()
            if isinstance(exc, sqlite3.Error):
                if getattr(exc, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise OutputConflict(f"Session in use: {path}") from exc
                raise ReadError(f"Cannot read session: {exc}") from exc
            if isinstance(exc, (ValueError, KeyError, TypeError)):
                raise ReadError(f"Invalid session metadata: {exc}") from exc
            raise

    def _check_roots(self):
        for root in (self.source, self.destination):
            if not root.is_absolute() or root.resolve() != root:
                raise OutputConflict(f"Session directory redirected: {root}")

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _discover(self):
        self._check_roots()
        known = {row[0] for row in self._db.execute("SELECT name FROM files")}
        for path in images(self.source, EXTENSIONS):
            if path.name not in known:
                try:
                    sha = None if path.is_symlink() else digest(path)
                except OSError:
                    sha = None
                with self._db:
                    self._db.execute("INSERT INTO files(name,id,sha) VALUES (?,?,?)",
                                     (path.name, uuid4().hex, sha))

    def _paths(self, name):
        if Path(name).name != name or Path(name).suffix.lower() not in EXTENSIONS:
            raise ConfigurationError("Invalid session filename")
        return self.source / name, self.destination / name

    def _verify(self, row):
        source, target = self._paths(row["name"])
        if source.is_symlink() or not source.is_file():
            raise ReadError(f"Source missing or linked: {source}")
        sha = digest(source)
        if row["sha"] is None:
            with self._db:
                self._db.execute("UPDATE files SET sha=? WHERE id=?", (sha, row["id"]))
        elif sha != row["sha"]:
            raise ReadError(f"Source changed: {source}")
        return source, target

    def _prepare(self, record, temp, decision=None):
        """Commit the exact expected bytes before the no-clobber link."""
        self._check_roots()
        row = self._row(record.source.name)
        self._verify(row)
        intent = dict(record=item_data(record), sha=digest(temp), decision=decision)
        with self._db:
            self._db.execute("UPDATE files SET intent=? WHERE id=?", (json.dumps(intent), row["id"]))

    def _row(self, name):
        return self._db.execute("SELECT * FROM files WHERE name=?", (name,)).fetchone()

    def _finish(self, record):
        data = json.dumps(item_data(record))
        intent = json.loads(self._row(record.source.name)["intent"] or "{}")
        with self._db:
            if intent.get("decision"):
                self._db.execute("INSERT OR REPLACE INTO approvals(id) SELECT id FROM files WHERE name=?",
                                 (record.source.name,))
            self._db.execute("""UPDATE files SET record=?, proposal=coalesce(proposal,?),
                output_sha=?, decision=?, intent=NULL, issue=NULL WHERE name=?""",
                (data, data if record.status == Status.NEEDS_REVIEW else None,
                 intent.get("sha") if record.action == FileAction.SAVED else None,
                 intent.get("decision"), record.source.name))

    def _reconcile(self, row):
        source, target = self._verify(row)
        if target.is_symlink():
            raise OutputConflict(f"Linked output: {target}")
        if row["intent"]:
            intent = json.loads(row["intent"])
            if "backup" in intent:
                folder = intent["backup"]
                if Path(folder).name != folder or not folder.startswith(".contentsonly-"):
                    raise OutputConflict("Invalid backup directory")
                backup = self.destination / folder / source.name
                if (not target.exists() and not backup.parent.is_symlink()
                        and backup.is_file() and not backup.is_symlink()
                        and digest(backup) == row["output_sha"]):
                    return self._restore_review(row)
                if not target.is_file() or digest(target) != row["output_sha"]:
                    raise OutputConflict(f"Unexpected output: {target}")
            elif target.exists():
                if not target.is_file() or digest(target) != intent["sha"]:
                    raise OutputConflict(f"Unexpected output: {target}")
                saved = _restore(intent["record"], source, target)
                self._finish(saved)
                return saved
            with self._db:
                self._db.execute("UPDATE files SET intent=NULL WHERE id=?", (row["id"],))
        if row["output_sha"]:
            if not target.is_file() or digest(target) != row["output_sha"]:
                raise OutputConflict(f"Saved output missing or modified: {target}")
        elif target.exists():
            raise OutputConflict(f"Output already exists: {target}")
        if row["record"]:
            record = _restore(json.loads(row["record"]), source, target)
            if record.action not in (FileAction.FAILED, FileAction.CONFLICT):
                return record
        return None

    def snapshot(self) -> BatchReport:
        """Read stored decisions without discovery, inference or file verification."""
        items = []
        for row in self._db.execute("SELECT * FROM files ORDER BY name"):
            source, target = self._paths(row["name"])
            data = row["issue"] or row["record"]
            if not data or row["intent"]:
                items.append(_problem(source, "incomplete", "Refresh required"))
            else:
                items.append(_restore(json.loads(data), source, target))
        return BatchReport(tuple(items))

    def last_confirmation(self) -> str | None:
        """Return the last recorded manual approval, if its order is known."""
        row = self._db.execute("SELECT id FROM approvals ORDER BY rowid DESC LIMIT 1").fetchone()
        return row[0] if row else None

    def _restore_review(self, row):
        source, target = self._paths(row["name"])
        proposal = _restore(json.loads(row["proposal"]), source, target)
        if proposal.status != Status.NEEDS_REVIEW:
            raise ConfigurationError("Invalid proposal")
        with self._db:
            self._db.execute("""UPDATE files SET record=proposal, output_sha=NULL,
                decision=NULL, intent=NULL, issue=NULL WHERE id=?""", (row["id"],))
            self._db.execute("DELETE FROM approvals WHERE id=?", (row["id"],))
        return proposal

    def reopen(self, file_id: str, expected_sha: str | None) -> FileRecord:
        """Return a result to review. Pass None only for a skipped input without output."""
        self._check_roots()
        row = self._db.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
        if (not row or row["intent"] or row["issue"] or expected_sha != row["output_sha"]):
            raise OutputConflict("Decision changed")
        record = self._reconcile(row)
        if not record or not record.source_size or record.action not in (
            FileAction.SAVED, FileAction.SKIPPED
        ):
            raise OutputConflict("Decision changed")
        if record.output and (not expected_sha or record.output.stat().st_nlink != 1):
            raise OutputConflict("Decision changed")
        if not row["proposal"]:
            if row["decision"]:
                raise OutputConflict("Decision changed")
            bounds = record.bounds or (0, 0, *record.source_size)
            _validate(record.source_size, bounds)
            proposal = replace(record, action=FileAction.WITHHELD, output=None,
                               status=Status.NEEDS_REVIEW, bounds=bounds)
            with self._db:
                self._db.execute("UPDATE files SET proposal=? WHERE id=?",
                                 (json.dumps(item_data(proposal)), file_id))
            row = self._row(row["name"])
        proposal = _restore(json.loads(row["proposal"]), *self._paths(row["name"]))
        if proposal.status != Status.NEEDS_REVIEW or proposal.action != FileAction.WITHHELD:
            raise ConfigurationError("Invalid proposal")
        if not record.output:
            return self._restore_review(row)
        folder = Path(tempfile.mkdtemp(prefix=".contentsonly-", dir=self.destination))
        with self._db:
            self._db.execute("UPDATE files SET intent=? WHERE id=?",
                             (json.dumps(dict(backup=folder.name)), file_id))
        record.output.rename(folder / row["name"])
        return self._restore_review(row)

    def resume(self, *, progress=None, on_item=None, prefetch: bool = False) -> BatchReport:
        """Reconcile the inventory and emit a full snapshot, including previous decisions.

        With prefetch enabled, decode one additional image in a worker. Inference,
        publication, database commits and callbacks remain sequential.
        """
        self._discover()
        rows = self._db.execute(
            "SELECT name, sha, record IS NULL AND intent IS NULL FROM files ORDER BY name"
        )
        files, candidates = [], []
        for name, sha, fresh in rows:
            source, target = self._paths(name)
            files.append(source)
            if prefetch and fresh and sha and not target.exists() and not target.is_symlink():
                candidates.append((source, sha))
        reader = None
        pending = set()
        issues = set()

        def visit(source):
            try:
                row = self._row(source.name)
                if row["issue"]:
                    issues.add(source)
                previous = self._reconcile(row)
            except OutputConflict as exc:
                return _problem(source, "output_conflict", str(exc), conflict=True)
            except OSError as exc:
                return _problem(source, "verification_error", str(exc))
            if previous:
                return previous
            if self._processor is None:
                processor = Processor.from_config(self.config)
                if _recipes(processor.registry, self.config, self._recipes) != self._recipes:
                    raise ModelError("Detector manifest changed since session creation")
                if self.config.model == "auto":
                    processor.registry.bind(processor._engine, device=self.config.device, snapshot=self._recipes)
                self._processor = processor
            pending.add(source)
            process = self._processor.process_file
            if self._review_cache is not None or reader is not None:
                def cache(path, bounds, image):
                    self._review_cache.prepare((self.id, row["id"], row["sha"]), path,
                                               self.config.jpeg_quality, bounds, image)

                def process(path):
                    return self._processor.process_file(
                        path, _on_review=cache if self._review_cache is not None else None,
                        _decode=reader.read if reader else None)

            item = process_entry(source, self.destination / source.name, process,
                                 before_publish=self._prepare)
            if item.action in (FileAction.WITHHELD, FileAction.SKIPPED):
                self._verify(self._row(source.name))
            return item

        def commit(item):
            if item.source in pending:
                self._finish(item)
            elif item.action in (FileAction.FAILED, FileAction.CONFLICT) or item.source in issues:
                issue = (json.dumps(item_data(item))
                         if item.action in (FileAction.FAILED, FileAction.CONFLICT) else None)
                with self._db:
                    self._db.execute("UPDATE files SET issue=? WHERE name=?", (issue, item.source.name))
            if on_item:
                on_item(item)

        if len(candidates) < 2:
            return process_paths(files, visit, progress, commit)
        following = {path: nxt for (path, _), nxt in zip(candidates, candidates[1:])}
        with ThreadPoolExecutor(max_workers=1) as executor:
            reader = _ReadAhead(executor, following)
            return process_paths(files, visit, progress, commit)

    def info(self) -> dict:
        """Return persisted metadata without inference or discovery."""
        rows = self._db.execute("SELECT * FROM files ORDER BY name")
        files = [dict(id=r["id"], name=r["name"], sha256=r["sha"], output_sha256=r["output_sha"],
                      issue=json.loads(r["issue"] or "null"), decision=r["decision"], publishing=bool(r["intent"]),
                      proposal=json.loads(r["proposal"] or "null"), record=json.loads(r["record"] or "null"))
                 for r in rows]
        return dict(id=self.id, created_at=self.created_at, source=str(self.source),
                    destination=str(self.destination), configuration=asdict(self.config),
                    recipes=self._recipes, files=files)

    def confirm(self, file_id: str, bounds: tuple[int, int, int, int] | None = None) -> FileRecord:
        """Approve a crop or the full frame, applying session quality to JPEG outputs."""
        self._check_roots()
        row = self._db.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
        if row is None:
            raise ConfigurationError("Unknown session file")
        record = self._reconcile(row)
        if record is None or record.status != Status.NEEDS_REVIEW:
            raise OutputConflict("File is not awaiting review")
        source, target = self._paths(row["name"])
        w, h = record.source_size
        full = bounds is None
        if full:
            bounds = (0, 0, w, h)
        _validate((w, h), bounds)
        x, y, right, bottom = bounds
        if not full and min(right - x, bottom - y) < 2:
            raise ConfigurationError("Invalid crop size")
        saved = replace(record, status=Status.UNCHANGED if full else Status.CROPPED,
                        action=FileAction.SAVED, output=target, bounds=tuple(bounds))

        def prepare(temp):
            self._prepare(saved, temp, "full_frame" if full else "crop")

        encoded = None
        if self._review_cache is not None:
            encoded = self._review_cache.take((self.id, file_id, row["sha"]), bounds)
        if full and not is_jpeg(target):
            publish(target, {source}, False, lambda tmp: shutil.copyfile(source, tmp), before_publish=prepare)
        elif encoded is not None:
            publish(target, {source}, False, lambda tmp: tmp.write_bytes(encoded), before_publish=prepare)
        else:
            image = decode(source)
            if image.shape[1::-1] != (w, h):
                raise ReadError("Source dimensions changed")
            save_result(target, image[y:bottom, x:right], source, self.config.jpeg_quality, before_publish=prepare)
        self._finish(saved)
        return saved

    def export_zip(self, target: str | Path, *, include_originals: bool = False,
                   progress=None, file_ids: set[str] | None = None) -> None:
        """Publish a session snapshot or selected file IDs without accepting pending crops."""
        from zipfile import ZipFile

        self._check_roots()
        target = Path(target)
        if target.suffix.lower() != ".zip" or target.exists() or target.is_symlink():
            raise OutputConflict("Choose a new ZIP file")
        rows = list(self._db.execute("SELECT * FROM files ORDER BY name"))
        if file_ids is not None:
            rows = [row for row in rows if row["id"] in file_ids]
            if len(rows) != len(file_ids):
                raise ConfigurationError("Unknown session file")
        if not rows:
            raise ReadError("Empty session")

        def write(temp):
            with ZipFile(temp, "w") as archive:
                for index, row in enumerate(rows, 1):
                    name = row["name"]
                    if row["issue"] or row["intent"] or "\\" in name or ":" in name:
                        raise OutputConflict(f"Unresolved session file: {name}")
                    record = self._reconcile(row)
                    if record is None:
                        raise OutputConflict(f"Unresolved session file: {name}")
                    if record.action == FileAction.SAVED:
                        path, expected = record.output, row["output_sha"]
                    else:
                        if record.status != Status.UNCHANGED and not include_originals:
                            raise OutputConflict("Originals require confirmation")
                        path, expected = record.source, row["sha"]
                    checksum = hashlib.sha256()
                    with path.open("rb") as src, archive.open(name, "w", force_zip64=True) as dst:
                        while chunk := src.read(1024 * 1024):
                            checksum.update(chunk)
                            dst.write(chunk)
                    if checksum.hexdigest() != expected:
                        raise ReadError(f"File changed during export: {name}")
                    if progress:
                        progress(index, len(rows))

        publish(target, set(), False, write)
