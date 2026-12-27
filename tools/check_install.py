"""Check built distributions and source installs in isolated temporary environments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SMOKE = """
import logging, os, sys
from pathlib import Path
assert "PYTHONPATH" not in os.environ
before = logging.root.handlers.copy()
import contentsonly as co
import numpy as np
assert before == logging.root.handlers
assert not {"PySide6", "tkinter", "torch", "PIL", "ultralytics"} & sys.modules.keys()
location = Path(co.__file__).resolve()
assert location.is_relative_to(Path(sys.argv[1]) if len(sys.argv)>1 else Path(sys.prefix)), location
assert location.with_name("py.typed").exists()
image = np.zeros((480,640,3), np.uint8)
image[100:380,160:480] = 220
p = co.Processor(model="heuristics")
r = p.process(image)
assert r.status is co.Status.CROPPED and r.bounds
r.save("originals/Лист.png")
assert p.process_file("originals/Лист.png").source_size == r.image.shape[1::-1]
assert len(p.process_folder("originals").items) == 1
import cv2
Path("Лист.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
print(location)
"""


def check_archives(wheel: Path, sdist: Path) -> None:
    """Compare every member with package source or allowed build metadata."""
    package = ROOT / "src" / "contentsonly"
    sources = {p.relative_to(ROOT / "src").as_posix(): p.read_bytes()
               for p in package.rglob("*") if p.is_file() and (p.suffix == ".py" or p.name == "py.typed")}
    prefix = wheel.name.split("-py")[0] + ".dist-info/"
    with zipfile.ZipFile(wheel) as archive:
        assert set(archive.namelist()) == set(sources) | {
            prefix + f for f in ("WHEEL", "METADATA", "RECORD", "top_level.txt", "entry_points.txt")}
        for path, data in sources.items():
            assert archive.read(path) == data, path
    docs = {"docs/archive.md", "docs/python-api.md", "docs/cli.md", "docs/report-format.md", "docs/detectors.md"}
    extra = {"pyproject.toml", "MANIFEST.in", "PKG-INFO", "setup.cfg"} | docs
    extra.update("src/contentsonly.egg-info/" + name for name in
                 ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "requires.txt", "top_level.txt", "entry_points.txt"))
    with tarfile.open(sdist) as archive:
        assert all(m.isfile() or m.isdir() for m in archive)
        files = {m.name.split("/", 1)[1]: m for m in archive if m.isfile()}
        assert set(files) == extra | {"src/" + path for path in sources}, set(files)
        for name in docs:
            assert archive.extractfile(files[name]).read() == (ROOT / name).read_bytes()
        for path, data in sources.items():
            assert archive.extractfile(files["src/" + path]).read() == data, path
    print("Verified", len(sources), "package files and archive metadata")


def check_cli(python: Path, folder: Path, env: dict[str, str]) -> None:
    """Exercise installed launchers from a separate Unicode working directory."""
    console = python.with_name("contentsonly.exe" if sys.platform == "win32" else "contentsonly")
    work = folder / "CLI проверка"
    work.mkdir()

    def run(*args, expected=0):
        proc = subprocess.run(args, cwd=work, env=env, capture_output=True, timeout=60)
        assert proc.returncode == expected, (args, proc.returncode, proc.stderr)
        return proc.stdout.decode("utf-8").strip()

    version = run(python, "-I", "-c", "from importlib.metadata import version;print(version('contentsonly'))")
    for entry in ([console], [python, "-m", "contentsonly"]):
        assert run(*entry, "--version") == "contentsonly " + version
        assert "batch" in run(*entry, "--help")
        doc = json.loads(run(*entry, "doctor", "--json"))
        assert doc["contentsonly_version"] == version
        assert not doc["packages"]["torch"]["present"]
        assert not doc["packages"]["PySide6"]["present"]
        assert not doc["packages"]["PIL"]["present"]
        assert run(*entry, "gui", expected=3) == ""
    page = folder / "Лист.png"
    doc = json.loads(run(console, "analyze", page, "--json", "--model", "heuristics"))
    assert doc["summary"]["saved"] == 0 and not list(work.iterdir())
    models = json.loads(run(console, "models", "--json"))
    assert any(model["id"] == "heuristics" for model in models["models"])
    assert json.loads(run(console, "crop", page, "-o", "crop.png", "--model", "heuristics",
                          "--json"))["summary"]["saved"] == 1
    assert (work / "crop.png").is_file()
    source = work / "input"
    source.mkdir()
    (source / page.name).write_bytes(page.read_bytes())
    batch = json.loads(run(console, "batch", source, "-o", "output", "--model", "heuristics",
                           "--session", "work.db", "--json"))
    assert batch["summary"]["saved"] == 1 and (work / "output" / page.name).is_file()
    assert json.loads(run(console, "resume", "work.db", "--json"))["items"] == batch["items"]
    print("Verified both CLI entry points", version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sdist", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archives-only", action="store_true", help="Check distribution contents only.")
    mode.add_argument("--wheel-only", action="store_true", help="Install and test just the supplied wheel.")
    args = parser.parse_args()
    if args.wheel_only == (args.sdist is not None):
        parser.error("Supply both distributions, or --wheel-only with one wheel")
    installs = [("wheel", [str(args.wheel.resolve())])]
    if not args.wheel_only:
        check_archives(args.wheel, args.sdist)
        if args.archives_only:
            return
        installs.extend([("sdist", [str(args.sdist.resolve())]), ("direct", ["."]), ("editable", ["-e", "."])])
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("DISPLAY", None)
    env.pop("CONTENTSONLY_CONFIG", None)
    env["PYTHONUTF8"] = "1"
    for name, spec in installs:
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            if folder.is_relative_to(ROOT):
                raise RuntimeError("Choose a temporary directory outside the checkout")
            env["CONTENTSONLY_MODEL_DIR"] = str(folder / "models")
            env["APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME"] = str(folder / "config")
            subprocess.run([sys.executable, "-m", "venv", str(folder / "venv")], cwd=folder, env=env, check=True, timeout=90)
            python = folder / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            cwd = ROOT if name in ("direct", "editable") else folder
            subprocess.run([python, "-m", "pip", "install", *spec], cwd=cwd, env=env, check=True, timeout=300)
            subprocess.run([python, "-m", "pip", "check"], cwd=folder, env=env, check=True, timeout=60)
            extra = [ROOT / "src"] if name == "editable" else []
            subprocess.run([python, "-I", "-c", SMOKE, *extra], cwd=folder, env=env, check=True, timeout=60)
            check_cli(python, folder, env)


if __name__ == "__main__":
    main()
