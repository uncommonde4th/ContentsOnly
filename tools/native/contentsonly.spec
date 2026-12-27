"""One dependency analysis and one shared onedir for both launchers."""
from importlib.metadata import distribution
import os
from pathlib import Path

root = Path(SPECPATH)
entries = ["cli_entry", "gui_entry"]
metadata = []
for name in ("contentsonly", "numpy", os.environ["CONTENTSONLY_BUILD_OPENCV"], "PySide6-Essentials", "shiboken6", "onnxruntime"):
    dist = distribution(name)
    entry, = [file for file in dist.files if file.name == "METADATA" and file.parent.name.endswith(".dist-info")]
    metadata.append((str(dist.locate_file(entry)), entry.parent.name))

analysis = Analysis(
    [str(root / (name + ".py")) for name in entries],
    datas=metadata,
    excludes=["tkinter", "_tkinter", "PIL", "contentsonly.gui.app", "torch", "torchvision", "ultralytics", "onnx", "onnxscript", "onnx_ir",
              "contentsonly.detectors.segmentation", "pytest", "setuptools", "pip"],
)
# Installation provenance can contain absolute paths from the build host.
analysis.datas = [item for item in analysis.datas if Path(item[0]).name != "direct_url.json"]
pyz = PYZ(analysis.pure)
scripts = {entry[0]: entry for entry in analysis.scripts if entry[0] in entries}
hooks = [entry for entry in analysis.scripts if entry[0] not in entries]


def launcher(script, name, console):
    return EXE(pyz, hooks + [scripts[script]], [], exclude_binaries=True, name=name,
               console=console, upx=False, strip=False)


cli = launcher("cli_entry", "contentsonly", True)
gui = launcher("gui_entry", "ContentsOnly-GUI", False)
app = COLLECT(cli, gui, analysis.binaries, analysis.datas, name="ContentsOnly", upx=False, strip=False)
