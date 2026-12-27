# ContentsOnly

Offline document cropping and manual review for archival photographs.

## Desktop for Linux and Windows

Download the matching x86-64 archive from [Releases](https://github.com/uncommonde4th/ContentsOnly/releases).
For the Qt client (0.4.0a3), extract the entire archive to a writable folder.
Start `ContentsOnly-GUI.exe` on Windows or `./ContentsOnly-GUI` on Linux.
Keep the `data/` folder when upgrading to preserve sessions and preferences.

The runtime-only distribution includes OpenCV and ONNX Runtime CPU.
Trained model weights are distributed separately only where permitted.
Without local weights, the default detector uses classical heuristics.

## From source

Use Python 3.14 in a virtual environment.

```bash
python -m pip install ".[gui,onnx]"
contentsonly gui
```

[Desktop](docs/archive.md) · [CLI](docs/cli.md) · [Python API](docs/python-api.md) · [Models](docs/detectors.md) · [Release process](docs/releases.md)
