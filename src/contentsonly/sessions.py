"""Local, single-writer SQLite sessions for protected folder processing."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from uuid import uuid4

from .api import Processor
from .config import ProcessorConfig
from .exceptions import ConfigurationError, ModelError, OutputConflict, ReadError
from .io.files import EXTENSIONS, decode, process_entry, process_paths
from .io.safe_output import images, publish, save_result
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
            if target.exists():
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

    def resume(self, *, progress=None, on_item=None) -> BatchReport:
        """Reconcile the inventory and emit a full snapshot, including previous decisions."""
        self._discover()
        files = [self._paths(row[0])[0] for row in self._db.execute("SELECT name FROM files ORDER BY name")]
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
            item = process_entry(source, self.destination / source.name, self._processor.process_file,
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
        """Approve an explicit rectangle or keep the original bytes when bounds is None."""
        self._check_roots()
        row = self._db.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
        if row is None:
            raise ConfigurationError("Unknown session file")
        record = self._reconcile(row)
        if record is None or record.status != Status.NEEDS_REVIEW:
            raise OutputConflict("File is not awaiting review")
        source, target = self._paths(row["name"])
        image = decode(source)
        w, h = record.source_size
        if image.shape[1::-1] != (w, h):
            raise ReadError("Source dimensions changed")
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

        if full:
            publish(target, {source}, False, lambda tmp: shutil.copyfile(source, tmp), before_publish=prepare)
        else:
            save_result(target, image[y:bottom, x:right], source, self.config.jpeg_quality, before_publish=prepare)
        self._finish(saved)
        return saved
