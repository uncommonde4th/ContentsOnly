"""Command-line entry point for local, protected document processing."""
import argparse
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout, nullcontext
from importlib import metadata
import logging
import os
from pathlib import Path
import sys
import sqlite3
import time
import tomllib

from .api import Processor
from .profiles import Profiles
from .sessions import Session
from .exceptions import ConfigurationError, ModelError, OutputConflict, ReadError
from .inspection import doctor, inspect_models
from .io.files import EXTENSIONS
from .reports import Report, check_report, decision_code, encode, save_report
from .results import FileAction, FileRecord


def version() -> str:
    try:
        return metadata.version("contentsonly")
    except metadata.PackageNotFoundError:
        project = Path(__file__).resolve().parents[2] / "pyproject.toml"
        with project.open("rb") as stream:
            return tomllib.load(stream)["project"]["version"]


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ConfigurationError(message)


def parser() -> Parser:
    root = Parser(prog="contentsonly", description="Detect and crop document photographs locally.",
                  allow_abbrev=False, color=False)
    root.add_argument("--version", action="version", version=f"%(prog)s {version()}")
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in (
        ("crop", "Save one approved crop."),
        ("batch", "Process direct children of a directory."),
        ("analyze", "Inspect a file or directory without saving images."),
        ("models", "List registered detectors and local requirements."),
        ("doctor", "Inspect this installation and compute devices."),
        ("resume", "Continue a trusted local session."),
        ("session", "Inspect a stored session."),
        ("gui", "Start the desktop client."),
    ):
        sub = commands.add_parser(name, help=description, description=description,
                                  color=False, allow_abbrev=False)
        if name in ("batch", "gui"):
            sub.add_argument("--session", type=Path, help="New batch database or existing desktop session.")
        if name in ("batch", "analyze", "crop", "gui"):
            sub.add_argument("--config", type=Path, help="User TOML file.")
            sub.add_argument("--profile", help="Named processing profile.")
        if name == "gui":
            continue
        sub.add_argument("--json", action="store_true", help="Write one JSON document to stdout.")
        if name == "session":
            sub.add_argument("operation", choices=["info"])
            sub.add_argument("session", type=Path)
            continue
        if name == "resume":
            sub.add_argument("session", type=Path)
        else:
            sub.add_argument("--model-dir", type=Path, help="Trusted local model directory.")
        if name == "doctor":
            sub.add_argument("--verify-models", action="store_true",
                             help="Load trusted local checkpoints and test CPU inference.")
        if name in ("models", "doctor"):
            continue
        if name != "resume":
            sub.add_argument("source", type=Path, help="Input file or directory as appropriate.")
            if name != "analyze":
                sub.add_argument("-o", "--output", required=True, type=Path,
                                 help="New image path." if name == "crop" else "Output directory.")
            sub.add_argument("--model", help="Detector ID or auto (default).")
            sub.add_argument("--device", choices=("cpu", "cuda"), help="Default: cpu.")
            sub.add_argument("--strict", action=argparse.BooleanOptionalAction, default=None, help="Require a specific detector without fallback.")
            if name != "analyze":
                sub.add_argument("--jpeg-quality", type=int, help="JPEG quality, 1 to 100 (default 95).")
        sub.add_argument("--report", type=Path, help="Publish a new UTF-8 JSON report.")
        mode = sub.add_mutually_exclusive_group()
        mode.add_argument("--quiet", action="store_true", help="Only show errors and requested JSON.")
        mode.add_argument("--verbose", action="store_true", help="Show file decisions on stderr.")
        if name != "crop":
            sub.add_argument("--no-progress", action="store_true", help="Disable interactive progress.")
    root.set_defaults(output=None, jpeg_quality=None, no_progress=False, session=None)
    return root


def error_code(exc: BaseException) -> int:
    if isinstance(exc, KeyboardInterrupt):
        return 130
    if isinstance(exc, ConfigurationError):
        return 2
    if isinstance(exc, OutputConflict):
        return 7
    if isinstance(exc, ModelError):
        return 4
    if isinstance(exc, (OSError, sqlite3.Error)):
        return 3
    return 1


def describe(exc: BaseException) -> str:
    if isinstance(exc, KeyboardInterrupt):
        return "Interrupted by user."
    if error_code(exc) == 1:
        return f"{type(exc).__name__}: {exc}"
    return str(exc)


def diagnostic(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def validate(args: argparse.Namespace) -> None:
    source, output = args.source, args.output
    if args.command == "batch" and not source.is_dir():
        raise ReadError(f"Expected an input directory: {source}")
    if args.command == "crop" and source.is_dir():
        raise ReadError(f"Expected an input file: {source}")
    if output is not None:
        if source.resolve() == output.resolve():
            raise OutputConflict("Input and output must differ.")
        if args.command == "crop" and output.suffix.lower() not in EXTENSIONS:
            raise ConfigurationError("Use a JPG, JPEG, PNG, BMP, TIF or TIFF output path.")
        if args.command == "batch" and output.exists() and not output.is_dir():
            raise OutputConflict(f"Expected an output directory: {output}")
        if any(p.exists() and not p.is_dir() for p in output.parents):
            raise OSError(f"Invalid output directory: {output.parent}")
    if args.report is not None:
        if args.session:
            db = args.session.resolve()
            report = args.report.resolve()
            if any(path == report or report in path.parents or path in report.parents
                   for path in (Path(str(db) + suffix) for suffix in ("", "-journal", "-wal", "-shm"))):
                raise OutputConflict("Report conflicts with session storage")
        check_report(args.report, source, output)


def process(args: argparse.Namespace) -> tuple[dict, int]:
    if args.command == "resume":
        with Session(args.session) as session:
            args.source, args.output = session.source, session.destination
            validate(args)
            return run_processing(args, session.config, session)
    validate(args)
    config = Profiles(args.config).resolve(args.profile, model=args.model, device=args.device,
        model_dir=args.model_dir, strict=args.strict, jpeg_quality=args.jpeg_quality)
    if args.session:
        with Session.create(args.session, args.source, args.output, config) as session:
            return run_processing(args, session.config, session)
    return run_processing(args, config)


def run_processing(args, config, session=None):
    source, output = (session.source, session.destination) if session else (args.source, args.output)
    report = Report(args.command, version(), config, source, output)
    folder = args.command in ("batch", "resume") or (args.command == "analyze" and args.source.is_dir())
    interactive = folder and sys.stderr.isatty() and not (args.quiet or args.no_progress)

    def progress(index: int, total: int, path: Path) -> None:
        if interactive:
            elapsed = time.monotonic() - report.start
            eta = f" ETA {elapsed * (total-index) / index:.0f}s" if index >= 2 else ""
            line = f"{index}/{total} ({100*index/total:.1f}%) elapsed {elapsed:.1f}s{eta}"
            print(f"\r{line:<65}", end="", file=sys.stderr, flush=True)

    def record(item: FileRecord) -> None:
        report.items.append(item)
        if item.action in (FileAction.FAILED, FileAction.CONFLICT) or args.verbose:
            details = " | ".join(d.message or d.code for d in item.diagnostics)
            decision = item.status.value if item.status else "unprocessed"
            diagnostic(("\n" if interactive else "") +
                       f"{item.source}: {decision}, {item.action.value}, {item.model or '-'} {item.runtime or '-'} {details}".rstrip())

    error = None
    completed = False
    try:
        if session:
            report.header["session_id"] = session.id
            session.resume(progress=progress, on_item=record)
        elif folder:
            processor = Processor.from_config(config)
            processor.process_folder(args.source, args.output, progress=progress, on_item=record)
        else:
            processor = Processor.from_config(config)
            record(processor.process_item(args.source, args.output))
        completed = True
        code = decision_code(report.items)
    except (Exception, KeyboardInterrupt) as exc:
        code, error = error_code(exc), describe(exc)
    finally:
        if interactive and report.items:
            diagnostic("")
    document = report.finish(completed, code, error)
    if args.report:
        try:
            save_report(args.report, document, args.source, args.output)
        except (Exception, KeyboardInterrupt) as exc:
            if code in (0, 6, 7) or error_code(exc) in (1, 130) and code != 130:
                code = error_code(exc)
            document.update(exit_code=code, error=" | ".join(filter(None, (error, describe(exc)))))
    return document, code


def display(data: dict) -> None:
    if "files" in data:
        print(f"Session {data['id']}  {data['created_at']}\n{data['source']} -> {data['destination']}")
        files = data["files"]
        print("Files:", len(files), "Pending:", sum(not f["record"] and not f["issue"] for f in files),
              "Issues:", sum(bool(f["issue"]) for f in files),
              "Review:", sum(not f["issue"] and (f["record"] or {}).get("status") == "needs_review" for f in files),
              "Confirmed:", sum(bool(f["decision"]) for f in files),
              "Publishing:", sum(f["publishing"] for f in files))
        return
    if "summary" in data:
        if "session_id" in data:
            print("Session snapshot:", data["session_id"])
        stats = data["summary"]
        print("  ".join(f"{key.replace('_', ' ').title()}: {v}" for key, v in stats.items()
                        if isinstance(v, int)))
        print("Detectors:", ", ".join(f"{k} ({v})" for k, v in stats["models"].items()) or "none")
        if stats["runtimes"]:
            print("Runtimes:", ", ".join(stats["runtimes"]))
        return
    if "python" in data:
        print(f"ContentsOnly {data['contentsonly_version']}  Python {data['python']}  "
              f"{data['os']} {data['architecture']}  CPU: {data['cpu']}  CUDA: {data['cuda']}")
        for package, details in data["packages"].items():
            info = details.get("error") or details["version"] or ("present" if details["present"] else "missing")
            print(f"{package}: {info}")
    print(f"Model directory: {data['model_dir']}\nPose directory: {data['pose_dir']}")
    for m in data["models"]:
        print(f"{m['id']}  {m['name']} {m['version']}  {m['architecture']}  {m['runtime']}  {','.join(m['devices'])}  "
              f"files: {'present' if m['files_present'] else 'missing'}  "
              f"dependencies: {', '.join(m['missing_dependencies']) + ' missing' if m['missing_dependencies'] else 'present'}  "
              f"verification: {m['verification']} {m.get('error', '')}".rstrip())
    for name, error in data["manifest_errors"].items():
        diagnostic(f"{name}: {error}")


def launch_gui(args) -> int:
    try:
        from tkinter import TclError
        from .gui.app import main as gui_main
    except ImportError as exc:
        raise OSError(f"Install contentsonly[gui] and Python with Tk support: {exc}") from exc
    try:
        if args.session and (args.profile or args.config):
            raise ConfigurationError("Sessions use stored settings")
        gui_main(args.session, args.config, args.profile)
    except TclError as exc:
        raise OSError(f"Cannot open the desktop client. Check the display and Tk installation: {exc}") from exc
    return 0


@contextmanager
def diagnostic_stream(machine: bool, quiet: bool) -> Iterator[None]:
    """Keep Python and native provider messages off the JSON output descriptor."""
    saved = None
    logger = logging.getLogger("contentsonly")
    previous = logger.propagate
    handler = logging.NullHandler()
    try:
        # Adapter failures are already surfaced by the structured diagnostics.
        logger.addHandler(handler)
        logger.propagate = False
        sink = open(os.devnull, "w", encoding="utf-8") if quiet else nullcontext(sys.stderr)
        with sink as stream:
            if (machine or quiet) and sys.stdout is sys.__stdout__ and sys.stderr is sys.__stderr__:
                sys.stdout.flush()
                saved = os.dup(1)
                os.dup2(stream.fileno(), 1)
            with redirect_stdout(stream):
                yield
    finally:
        if saved is not None:
            os.dup2(saved, 1)
            os.close(saved)
        logger.propagate = previous
        logger.removeHandler(handler)


def main(argv: list[str] | None = None) -> int:
    """Run one command and return a shell exit code."""
    argv = sys.argv[1:] if argv is None else argv
    machine = "--json" in argv
    args = None
    try:
        args = parser().parse_args(argv)
        if args.command == "gui":
            return launch_gui(args)
        with diagnostic_stream(machine, getattr(args, "quiet", False)):
            if args.command == "session":
                with Session(args.session) as session:
                    data = session.info()
                data.update(command="session info", contentsonly_version=version(), exit_code=0)
                code = 0
            elif args.command in ("models", "doctor"):
                data = (doctor(args.model_dir, args.verify_models) if args.command == "doctor"
                        else inspect_models(Processor(model_dir=args.model_dir)))
                data.update(command=args.command, contentsonly_version=version())
                code = 4 if any(m["verification"] == "failed" for m in data["models"]) else 0
            else:
                data, code = process(args)
    except (Exception, KeyboardInterrupt) as exc:
        code = error_code(exc)
        data = {"completed": False, "exit_code": code, "error": describe(exc)}
    if data.get("error"):
        diagnostic(data["error"])
    if machine and "models" in data and code:
        for model in data["models"]:
            if model.get("error"):
                diagnostic(f"{model['id']}: {model['error']}")
    if "summary" in data and not args.quiet:
        for reason, count in data["summary"]["fallbacks"].items():
            diagnostic(f"Detector fallback ({count}): {reason}")
    if machine:
        text = encode(data)
        if hasattr(sys.stdout, "buffer"):
            sys.stdout.buffer.write(text.encode("utf-8", errors="backslashreplace"))
        else:
            sys.stdout.write(text)
    elif not getattr(args, "quiet", False) and ("summary" in data or "models" in data or "files" in data):
        display(data)
    return code
