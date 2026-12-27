"""Verify the checksum, extract the archive and run the actual native executables."""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile

import cv2
import numpy as np
from onnx import TensorProto, helper

from contentsonly.detectors.registry import BUILTINS
from build_native import ROOT, WINDOWS, audit


def synthetic_model(folder: Path) -> None:
    """An input-dependent grayscale graph, created outside the package after archiving."""
    folder.mkdir()
    x = helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1, 3, 384, 384])
    y = helper.make_tensor_value_info("probability", TensorProto.FLOAT, [1, 1, 384, 384])
    mean = helper.make_node("ReduceMean", ["rgb"], ["probability"], axes=[1], keepdims=1)
    graph = helper.make_graph([mean], "smoke", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    data = model.SerializeToString()
    (folder / "test.onnx").write_bytes(data)
    spec = asdict(BUILTINS["seg62-onnx"])
    spec.update(name="Synthetic", version="1", origin="Generated test", license="Test only",
                files={"graph": ["test.onnx", hashlib.sha256(data).hexdigest()]})
    (folder / "synthetic.json").write_text(json.dumps(spec), encoding="utf-8")


def check_xcb(app: Path) -> None:
    """Check the extracted Qt plugin using the PyInstaller loader search path."""
    internal = app / "_internal"
    plugin = internal / "PySide6/Qt/plugins/platforms/libqxcb.so"
    if not plugin.is_file():
        raise FileNotFoundError(f"Missing Qt X11 plugin: {plugin}")
    paths = [str(internal), os.environ.get("LD_LIBRARY_PATH", "")]
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(filter(None, paths)), LC_ALL="C")
    result = subprocess.run(["ldd", str(plugin)], env=env, capture_output=True,
                            text=True, errors="replace", timeout=30)
    report = result.stdout + result.stderr
    if result.returncode or "not found" in report:
        raise RuntimeError(f"Unresolved Qt X11 dependencies for {plugin}\n{report}")
    print("Verified Qt X11 plugin dependencies")


def smoke(app: Path, work: Path, bundled: bool) -> None:
    inventory = (app / "BUILD.txt").read_text(encoding="utf-8")
    assert ("runtime-only" in inventory) == (not bundled)
    assert (app / "README.md").is_file() and (app / "licenses/Python.txt").is_file()
    suffix = ".exe" if WINDOWS else ""
    cli = app / ("contentsonly" + suffix)
    gui = app / ("ContentsOnly-GUI" + suffix)
    if WINDOWS:
        import pefile
        for exe, subsystem in ((gui, 2), (cli, 3)):
            with pefile.PE(str(exe), fast_load=True) as pe:
                assert pe.FILE_HEADER.Machine == 0x8664
                assert pe.OPTIONAL_HEADER.Subsystem == subsystem, exe

    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "CONTENTSONLY_CONFIG", "CONTENTSONLY_MODEL_DIR",
                "VIRTUAL_ENV", "TCL_LIBRARY", "TK_LIBRARY"):
        env.pop(key, None)
    env.update(HOME=str(work), USERPROFILE=str(work), APPDATA=str(work), XDG_CONFIG_HOME=str(work))

    def run(*cmd, codes=(0,)):
        result = subprocess.run(cmd, cwd=work, env=env, capture_output=True, timeout=60)
        if result.returncode not in codes:
            details = (result.stderr + result.stdout).decode("utf-8", errors="replace")
            raise RuntimeError(f"{cmd} exited {result.returncode}\n{details}")
        return result

    assert run(cli, "--version").stdout.decode().strip() == "contentsonly " + version("contentsonly")
    error = run(cli, "invalid-command", codes=(2,))
    assert error.stderr and not error.stdout
    doctor = json.loads(run(cli, "doctor", "--verify-models", "--json").stdout)
    packages = doctor["packages"]
    assert all(packages[k]["present"] for k in ("PySide6", "onnxruntime", "cv2", "numpy"))
    assert not any(packages[k]["present"] for k in ("torch", "torchvision", "ultralytics", "tkinter", "PIL"))
    seg = next(m for m in doctor["models"] if m["id"] == "seg62-onnx")
    assert seg["verification"] == ("passed" if bundled else "not_installed"), seg

    page = work / "Лист 01.png"
    image = np.zeros((480, 640, 3), np.uint8)
    image[100:380, 160:480] = 255
    page.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    models = work / "models"
    synthetic_model(models)
    for extra, expected in [(["--model-dir", models, "--model", "synthetic", "--strict"], "Synthetic"),
                            ([], "Seg62 ONNX" if bundled else "heuristics")]:
        result = run(cli, "analyze", page, "--json", *extra, codes=(0, 6))
        report = json.loads(result.stdout)
        item, = report["items"]
        assert report["completed"] and report["exit_code"] == result.returncode
        assert item["model"] == expected and not item["output"], item
        if expected != "heuristics":
            assert item["runtime"] == "onnxruntime" and not item["fallbacks"], item
        if expected == "Synthetic":
            assert item["bounds"] and item["confidence"] > 0.9, item
        print("Verified", expected, item["runtime"], item["status"])
    assert not (app / "data").exists()
    if not WINDOWS and env.get("QT_QPA_PLATFORM") == "xcb":
        check_xcb(app)
    run(gui, "--smoke-test")
    assert (app / "data/settings.ini").is_file()
    assert (app / "licenses/LGPL-3.0-only.txt").is_file()
    print("Verified desktop startup and Qt image resources")


def check(folder: Path, bundled: bool) -> None:
    archive, = folder.glob("*.zip" if WINDOWS else "*.tar.gz")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert Path(str(archive) + ".sha256").read_text("ascii") == f"{digest}  {archive.name}\n"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        if base.is_relative_to(ROOT):
            raise RuntimeError("Choose a temporary directory outside the checkout")
        if WINDOWS:
            with zipfile.ZipFile(archive) as z:
                z.extractall(base)
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(base, filter="data")
        app = base / "ContentsOnly"
        audit(app, bundled)
        work = base / "Работа CLI"
        work.mkdir()
        smoke(app, work, bundled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect-seg62", action="store_true")
    args = parser.parse_args()
    check(args.folder, args.expect_seg62)
