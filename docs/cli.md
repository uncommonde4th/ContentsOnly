# ContentsOnly command line

Use ContentsOnly to inspect document photographs or publish protected crops. The console script and `python -m contentsonly` call the same entry point. The processing commands run without a display.

## Installation

From a checkout, use a Python 3.14 virtual environment. Pick the installation that fits your workflow.

```bash
python -m pip install .
python -m pip install ".[ml]"
python -m pip install ".[gui]"
python -m pip install ".[full]"
```

The base installation provides classical processing. The `onnx` extra adds ONNX Runtime for CPU inference. The ML extra adds PyTorch, torchvision and Ultralytics. The desktop extra adds Pillow and requires Tk and a working display. No model weights are distributed. Use only trusted local checkpoints.

```text
contentsonly --help
contentsonly --version
contentsonly crop --help
contentsonly batch --help
python -m contentsonly doctor
```

## Commands

| Command | Operation |
|---|---|
| `crop INPUT -o FILE` | Analyze one file and save an accepted crop with the requested extension |
| `batch DIRECTORY -o DIRECTORY` | Visit direct children in name order, preserving filenames and extensions |
| `analyze INPUT` | Inspect a file or directory without publishing images or creating an image output directory |
| `models` | Show detector IDs, names, versions, architectures, devices, file presence and importable dependencies |
| `doctor` | Show version, OS, CPU architecture, Python, dependencies, CPU and CUDA availability, model directories and detector inventory |
| `gui` | Open the desktop client |

```bash
contentsonly crop "incoming/page 01.jpg" -o "results/page 01.png" --model heuristics
contentsonly batch incoming -o results --jpeg-quality 95 --report first-run.json
contentsonly analyze incoming --report inspection.json --json
contentsonly models --model-dir ./trusted-models --json
contentsonly doctor --model-dir ./trusted-models
contentsonly doctor --verify-models --model-dir ./trusted-models --json
contentsonly gui
```

Use a new report path on every run. Direct children with JPG, JPEG, PNG, BMP, TIF and TIFF extensions are eligible for directory processing. These are also the supported output extensions for `crop`. Available codecs depend on OpenCV. Multi-page inputs use the first decoded raster. Files are processed sequentially with one processor per command. There is no recursive or overwrite mode.

Automatic processing publishes only `cropped` images. An `unchanged` full frame and a `not_found` miss are skipped. A `needs_review` item has proposed bounds and no saved output. Protection is always enabled. A successful empty directory run creates no image directory. A corrupt file does not prevent subsequent files from running.

## Options

| Option | Commands | Meaning |
|---|---|---|
| `-o PATH`, `--output PATH` | crop, batch | Required destination. Use a distinct path |
| `--model ID` | crop, batch, analyze | Default `auto`. Also accepts `seg62-onnx`, `seg62`, `pose`, `heuristics` and registered IDs |
| `--model-dir PATH` | All except gui | Select one local installation |
| `--device cpu\|cuda` | crop, batch, analyze | CPU by default. CUDA requires an appropriate ML runtime. Heuristics use CPU |
| `--strict` | crop, batch, analyze | Require a specific detector and stop if it cannot load or run. Incompatible with auto |
| `--jpeg-quality N` | crop, batch | JPEG quality from 1 to 100. Default 95 |
| `--report PATH` | crop, batch, analyze | Publish a new UTF-8 processing report. Use a JSON filename |
| `--json` | All except gui | Emit one JSON document on stdout |
| `--quiet` | crop, batch, analyze | Suppress optional messages and progress. Errors and requested JSON remain |
| `--verbose` | crop, batch, analyze | Print per-file decisions on stderr. Incompatible with quiet |
| `--no-progress` | batch, analyze | Disable interactive progress |
| `--verify-models` | doctor | Verify local files and exercise trusted detectors with a synthetic CPU input |

## Model selection and diagnostics

On CPU, auto first tries an installed Seg62 ONNX graph. The remaining order is PyTorch Seg62, YOLO Pose and CPU heuristics. Use `--model seg62-onnx --strict` to require ONNX inference. An explicit ML ID can fall back to heuristics unless strict selection is enabled. Inspect the actual detector and fallback diagnostics in the report. The directory priority is explicit option, absolute `CONTENTSONLY_MODEL_DIR`, then `~/.contentsonly/models` and an optional installation under `sys.prefix/share/contentsonly/models`. Without these installations, a source checkout can use its own development directories. See [detector manifests](detectors.md) for file roles and registration.

`models` and ordinary `doctor` do not deserialize checkpoints. Presence means the file exists or the module is discoverable. It does not confirm that inference works. Doctor can import torch to check CUDA. Optional dependencies may be missing in a healthy base installation. Deep verification skips wholly absent ML installations and reports failures for incomplete or unusable installations. It tests a CPU execution path, without evaluating accuracy. Deserialization of untrusted checkpoints can execute code.

## Automation

Progress uses interactive stderr only. It shows completed count, percentage, elapsed time and an estimated time remaining after the second item. Keep stdout separate from stderr when parsing JSON. See [report format](report-format.md). In analysis, `summary.cropped` counts proposals and `summary.saved` stays zero.

### Bash

```bash
code=0
contentsonly batch "incoming photos" -o "processed" --json --report run-01.json > stdout.json || code=$?
case "$code" in
  0) echo "Finished" ;;
  6) echo "Inspect withheld items in run-01.json" ;;
  *) echo "Processing returned $code" >&2; exit "$code" ;;
esac
python -c 'import json; print(json.load(open("run-01.json", encoding="utf-8"))["summary"])'
```

### PowerShell 7

```powershell
$env:CONTENTSONLY_MODEL_DIR = (Resolve-Path "./trusted-models").Path
$payload = contentsonly analyze "./incoming photos" --model seg62 --strict --json
$code = $LASTEXITCODE
if ($code -notin @(0, 6)) { throw "ContentsOnly returned $code" }
$report = ($payload -join [Environment]::NewLine) | ConvertFrom-Json
$report.items | Where-Object status -eq "needs_review" | Select-Object source, bounds, review_reasons
```

## Exit codes

| Code | Meaning |
|---:|---|
| 0 | Completed, including empty input directories, unchanged frames and normal misses |
| 1 | Unexpected internal error or all entries failed with a processing error |
| 2 | Invalid arguments or configuration |
| 3 | Input, publication or GUI setup error, including all entries failing I/O |
| 4 | Required model unavailable or failed explicit verification |
| 5 | Some entries failed and others did not |
| 6 | Manual review required |
| 7 | Output or report conflict |
| 130 | Interrupted by the user |

On a completed traversal, file failures take precedence over conflicts, then manual review. A mixture of saved and conflicting outputs alone returns 7. A strict model error stops traversal with 4. A report write failure overrides success, review or conflict with its own code. Interruption takes priority. Inspect individual actions for mixed outcomes.

Files are published without replacement using a temporary file and a hard link on the destination filesystem. A filesystem without hard links produces a write error. Reports reject existing paths, symlink or junction parents, image and model extensions and conflicts with image output paths. Shell redirection itself can truncate existing files before the program runs. Prefer `--report` for no-clobber publication.

Ctrl+C during traversal keeps published files. If processing started, the command attempts to return the recorded prefix with `completed=false`. A second interrupt or a failure during publication can prevent report creation. Check actual files before retrying. Reports never grant permission to write or overwrite files.

## Python equivalents

For the same per-file policy use `processor.process_item(source, output=None)`. It returns a lightweight `FileRecord` including the file action. For directory jobs, `processor.process_folder(source, destination, on_item=callback)` delivers each record before the existing progress callback. Both callbacks execute synchronously. See the [Python API](python-api.md) for image access and in-memory processing.

## Local sessions and profiles

Use a new private SQLite file on a local disk. Open only trusted databases and TOML files. A session can reference local model checkpoints and output directories.

```bash
contentsonly batch originals -o processed --session work.db --model heuristics
contentsonly session info work.db --json
contentsonly resume work.db --report snapshot.json
contentsonly gui --session work.db
```

A session holds an exclusive lock while open. Use `.db`, `.sqlite` or `.sqlite3`. Resume checks SHA-256 hashes, adds new direct children and retries unfinished work. Restore changed or missing originals and outputs from backups, or start a separate session in a new destination. A renamed file counts as a missing original and a new input. Keep folders stable during a run. Existing outputs are never replaced.

The desktop **New crop session** button starts protected processing with the selected directories and settings. **Open and resume** checks the inventory and continues processing. Use the existing review queue to adjust a rectangle or keep the original frame. Each confirmation is committed immediately. Sessions use one fixed calibration, taken from the active desktop calibration when available. They exclude copy-only and overwrite modes.

Processing commands and the desktop read `~/.config/contentsonly/config.toml` on Linux (respecting `XDG_CONFIG_HOME`) or `%APPDATA%\contentsonly\config.toml` on Windows. Set `CONTENTSONLY_CONFIG` or supply `--config PATH` to choose another file. Example TOML follows.

```toml
[defaults]
device = "cpu"
jpeg_quality = 95

[profiles.book]
model = "heuristics"
strict = true

[profiles.book.calibration]
edge_threshold = 70
```

Run `contentsonly batch originals -o processed --profile book --jpeg-quality 90`. Explicit options (including `--no-strict`) override the profile, then user defaults and built-in defaults. Use an absolute `model_dir` in TOML. Calibration is replaced as a unit. **Save profile** creates a new file under `config.profiles/` next to the configuration file. Resume always uses the stored settings. An occupied database or output conflict returns 7, a pending review returns 6 and input failures follow the usual error codes. Successful `session info` returns 0 even with pending work.
