# ContentsOnly desktop and command line

Keep the extracted directory intact, including `_internal`. No Python installation is required.
Use the x86-64 build for your operating system. Linux requires a compatible glibc and desktop libraries.
The Qt Widgets desktop needs a display and a writable application folder.
Settings and sessions live in `data/` beside the executables. Preserve this
folder when upgrading. Keep photos outside the application folder.
See [Desktop guide](docs/archive.md). The CLI works without one.

## Windows

Double-click `ContentsOnly-GUI.exe`. In PowerShell, run the following from the extracted directory.

```powershell
.\contentsonly.exe --version
.\contentsonly.exe doctor --verify-models
.\contentsonly.exe analyze "C:\Photos\page.jpg" --json
.\contentsonly.exe batch "C:\Photos" -o "C:\Results"
```

## Linux

Extract with `tar -xzf ContentsOnly-VERSION-linux-x86_64.tar.gz` to preserve permissions and links.
From the extracted directory, run the following.

```bash
./ContentsOnly-GUI
./contentsonly --version
./contentsonly doctor --verify-models
./contentsonly analyze ./page.jpg --json
./contentsonly batch ./photos -o ./results
```

## Models and safety

See `BUILD.txt` for the installed version and model inventory. CI archives are **runtime-only**. They include
the ONNX CPU runtime and classical processing, with no trained or test weights. A private build may include Seg62.
When available, automatic CPU selection tries the built-in Seg62 ONNX graph first. Check the actual
runtime and any fallback in the report. Require inference with `--model seg62-onnx --strict`.

To use trusted external models, set `CONTENTSONLY_MODEL_DIR` to an absolute directory before launching
either program, or pass `--model-dir PATH` to the CLI. Compatible ONNX models need a JSON manifest.
See `docs/detectors.md` and `docs/cli.md`. The user models directory takes precedence over bundled models.
These native builds omit PyTorch, Ultralytics and the export tools.

Use a separate output directory. Review withheld proposals in the desktop client using the same session.
Exit code 6 indicates pending review. Existing files are protected.

## Notices

Qt, PySide6 Essentials and Shiboken6 are dynamically loaded from `_internal`.
The corresponding package versions are listed in `BUILD.txt`. See the
[Qt sources](https://download.qt.io/official_releases/qt/) and
[Qt for Python sources](https://code.qt.io/cgit/pyside/pyside-setup.git/).
The LGPLv3 and GPLv3 texts are included under `licenses/`.

Dependency license texts and notices are under `licenses/`. The project has no standalone license file
in this checkout. This build grants no additional redistribution rights for ContentsOnly, trained weights
or training data. Check applicable rights before sharing.
