"""Build both native launchers and package only the fresh onedir tree."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, distribution, version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WINDOWS = sys.platform == "win32"
HEADLESS = "opencv-python-headless"


def opencv_package() -> str | None:
    installed = []
    for package in (HEADLESS, "opencv-python", "opencv-contrib-python", "opencv-contrib-python-headless"):
        try:
            distribution(package)
        except PackageNotFoundError:
            continue
        installed.append(package)
    if len(installed) > 1 or any("contrib" in name for name in installed):
        raise RuntimeError(f"Use a clean Python environment. Unexpected OpenCV packages: {installed}")
    return installed[0] if installed else None


def install() -> None:
    """Stage an isolated package with the same OpenCV constraint and no HighGUI."""
    if opencv_package() == "opencv-python":
        raise RuntimeError("Use a fresh environment for the headless installation")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        project = (ROOT / "pyproject.toml").read_text("utf-8")
        if project.count('"opencv-python>=') != 1:
            raise ValueError("Check the OpenCV dependency in pyproject.toml")
        project = project.replace('"opencv-python>=', f'"{HEADLESS}>=')
        (stage / "pyproject.toml").write_text(project, encoding="utf-8")
        (stage / "docs").mkdir()
        shutil.copyfile(ROOT / "docs/python-api.md", stage / "docs/python-api.md")
        for path in (ROOT / "src/contentsonly").rglob("*"):
            if path.suffix == ".py" or path.name == "py.typed":
                target = stage / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        pip = [sys.executable, "-m", "pip"]
        subprocess.run([*pip, "install", ".[gui,onnx]", "pyinstaller==6.22.3", "onnx==1.24.0"],
                       cwd=stage, check=True)
        subprocess.run([*pip, "check"], cwd=stage, check=True)


def seg62() -> tuple[str, str]:
    from contentsonly.detectors.registry import BUILTINS
    return BUILTINS["seg62-onnx"].files["graph"]


def verified_graph(path: Path) -> bytes:
    """Validate the exact bytes that will be packaged."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != seg62()[1]:
        raise ValueError(f"Seg62 SHA-256 mismatch: {path}")
    return data


def write_notices(app: Path, bundled: bool, opencv: str) -> None:
    licenses = app / "licenses"
    shutil.copytree(HERE / "notices", licenses, ignore=shutil.ignore_patterns("Tk.txt", "Tcl.txt"))
    prefix = Path(sys.base_prefix)
    candidates = [prefix / "LICENSE.txt", Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"]
    python_license = next((p for p in candidates if p.is_file()), None)
    if not python_license:
        raise FileNotFoundError("Cannot locate the Python installation license")
    shutil.copyfile(python_license, licenses / "Python.txt")
    lines = [f"ContentsOnly {version('contentsonly')}", f"Python {platform.python_version()}",
             f"Platform {platform.system()} x86_64",
             f"Private Seg62 SHA-256 {seg62()[1]}" if bundled else "runtime-only - no model weights included"]
    for package in ("numpy", opencv, "PySide6-Essentials", "shiboken6", "onnxruntime", "protobuf",
                    "flatbuffers", "packaging", "pyinstaller"):
        dist = distribution(package)
        lines.append(f"{package} {dist.version}")
        if package in ("PySide6-Essentials", "shiboken6"):
            (licenses / f"{package}.txt").write_text(dist.read_text("METADATA"), encoding="utf-8")
            continue
        for item in dist.files:
            if not any(token in item.name.lower() for token in ("license", "notice", "copying", "privacy.md")):
                continue
            if ".." in item.parts or item.is_absolute():
                raise ValueError(f"Unexpected license path in {package}")
            dest = licenses / package / item
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(item), dest)
        if not (licenses / package).is_dir():
            raise FileNotFoundError(f"No license found for {package}")
    (app / "BUILD.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(HERE / "README.md", app / "README.md")
    (app / "docs").mkdir()
    for name in ("archive.md", "cli.md", "detectors.md", "python-api.md", "report-format.md"):
        shutil.copyfile(ROOT / "docs" / name, app / "docs" / name)


def audit(app: Path, bundled: bool) -> None:
    """Reject unexpected models, build metadata and links outside the bundle."""
    expected = app / "_internal/share/contentsonly/models" / seg62()[0]
    for path in app.rglob("*"):
        if path.is_symlink() and not path.resolve(strict=True).is_relative_to(app):
            raise ValueError(f"External link: {path}")
        if (path.name.startswith(".") and path.name != ".libs") or path.name.lower() in {
            "direct_url.json", "torch", "torchvision", "ultralytics", "onnx", "onnxscript", "onnx_ir"
        }:
            raise ValueError(f"Excluded component: {path}")
        if path.name.lower().endswith((".pt", ".pth", ".onnx", ".safetensors", ".onnx.data")):
            if not bundled or path != expected:
                raise ValueError(f"Unexpected weights: {path}")
    if bundled:
        verified_graph(expected)


def build(output: Path, model: Path | None) -> None:
    if sys.platform not in ("win32", "linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("Only native x86-64 Linux and Windows builds are supported")
    if os.environ.get("GITHUB_ACTIONS") and model:
        raise ValueError("Private Seg62 builds are local only")
    opencv = opencv_package()
    if not opencv:
        raise RuntimeError("Install native build dependencies with --install first")
    graph = verified_graph(model) if model else None
    name = f"ContentsOnly-{version('contentsonly')}-{'windows' if WINDOWS else 'linux'}-x86_64"
    output.mkdir(parents=True, exist_ok=True)
    archive = output / (name + (".zip" if WINDOWS else ".tar.gz"))
    checksum = archive.with_name(archive.name + ".sha256")
    if archive.exists() or checksum.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp).resolve()
        subprocess.run([sys.executable, "-m", "PyInstaller", "--distpath", str(stage / "dist"),
                        "--workpath", str(stage / "work"), str(HERE / "contentsonly.spec")],
                       check=True, timeout=900, env=dict(os.environ, CONTENTSONLY_BUILD_OPENCV=opencv))
        app = stage / "dist/ContentsOnly"
        write_notices(app, graph is not None, opencv)
        if graph:
            models = app / "_internal/share/contentsonly/models"
            models.mkdir(parents=True)
            (models / seg62()[0]).write_bytes(graph)
        audit(app, graph is not None)
        package = stage / archive.name
        if WINDOWS:
            with zipfile.ZipFile(package, "x", compression=zipfile.ZIP_DEFLATED) as z:
                for file in app.rglob("*"):
                    if file.is_file():
                        z.write(file, file.relative_to(app.parent))
        else:
            with tarfile.open(package, "x:gz", compresslevel=6) as tar:
                tar.add(app, arcname=app.name)
        with package.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with archive.open("xb") as target:
                shutil.copyfileobj(stream, target)
        with checksum.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(f"{digest}  {archive.name}\n")
        variant = "private Seg62" if graph else "runtime-only"
        print(f"{variant}  {archive.name}  {archive.stat().st_size} bytes  {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--install", action="store_true", help="Install headless build dependencies and exit.")
    mode.add_argument("--seg62", type=Path, help="Local only. Require and embed this verified Seg62 graph.")
    parser.add_argument("--output", type=Path, default=Path("dist/native"))
    args = parser.parse_args()
    if args.install:
        install()
    else:
        build(args.output, args.seg62)
