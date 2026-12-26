# Local document detectors

Create one processor per worker. See the [public API](python-api.md) for installation and model directory precedence. The registry imports ML libraries and verifies the required files on first use. The public `contentsonly.Processor()` defaults to automatic selection and protected output. The low-level processor below retains its compatibility defaults.

```python
from contentsonly.detectors.registry import Registry
from contentsonly.results import Status

registry = Registry()
processor = registry.processor(model="auto", device="cpu")
result = processor.process(bgr, safe=True)
print(result.model, result.version, result.device, result.diagnostics)
if result.status == Status.NEEDS_REVIEW:
    print("Review proposal", result.bounds)  # No output pixels
elif result.status == Status.CROPPED:
    crop = result.image

registry.bind(processor, "heuristics")
```

The input is a decoded, correctly oriented H × W × 3 uint8 BGR array. Supply `safe=True` to apply the same protection as the desktop batch path. This low-level array method requires opting into protection. Bounds are half-open in input pixels. Use `processor.detect(bgr)` for the detection alone. Calling both methods separately runs inference twice.

## Choices

- `auto` on CPU starts with Seg62 ONNX when its graph exists. The remaining order is PyTorch Seg62, YOLO Pose and CPU heuristics. The built-in Seg62 pair is local only. Its files are `.contentsonly-models/pilot44.pt` and `.contentsonly-models/seg62.pt` under the source checkout. The default pose file is `models/doc_detector.pt`. The registry accepts alternate `directory` and `pose_directory` paths.
- `seg62-onnx`, `seg62`, `pose` or a custom ID selects one ML adapter with a CPU heuristic fallback. Select `heuristics` for direct CPU operation without torch or Ultralytics. CPU is the default. CUDA requires a compatible runtime and hardware.
- `registry.manifests` exposes the configured recipes. `available()` checks file presence only. Loading checks every declared SHA-256 before constructing an adapter. Providers and failures are cached per selection. Rebind after installing or repairing files. Unknown IDs raise an error. Rejected JSON manifests appear in `registry.errors`.
- Check `result.model` and diagnostic codes such as `model_unavailable`, `model_miss` and `inference_error`. An inference exception requires review in safe mode. An invalid paper mask retains a full-frame review proposal. Batch statistics include model counts and per-file fallback records when applicable.

## Adding compatible weights

Only install trusted checkpoints. A digest from the same source as the checkpoint detects accidental changes but does not establish trust. The Ultralytics checkpoint loader can deserialize Python objects. The paper decoder uses a strict tensor state dictionary.

Create a local JSON manifest alongside the weights. The filename stem is the new ID. Use lowercase letters, digits, underscores and hyphens. The example assumes both files already exist and their provenance has been checked.

```python
from dataclasses import asdict
from hashlib import sha256
import json
from contentsonly.detectors.registry import Registry

folder = Registry().directory
spec = asdict(Registry().manifests["seg62"])
spec.update(name="Paper candidate", version="1", origin="Local training", license="Local only")
for role, filename in {"encoder": "encoder.pt", "decoder": "decoder.pt"}.items():
    spec["files"][role] = [filename, sha256((folder / filename).read_bytes()).hexdigest()]
with (folder / "candidate.json").open("x", encoding="utf-8") as stream:
    json.dump(spec, stream, indent=2)
processor = Registry().processor("candidate")
```

For pose use the `pose` template and the single `weights` role. Custom manifests cannot override built-ins or change a recipe. Restart the desktop client to refresh the list. For ONNX use the `seg62-onnx` template and the single `graph` role with a local `.onnx` filename. Auto selection stays pinned to built-in IDs.

## Adapter contract

Implement `Detector.detect(image) -> Detection` and inject it with `Processor(detector=adapter)`. Keep the input immutable. Supply a four-point `contour` in source coordinates for cropping, or `None` on a miss. For paper segmentation this rectangle encloses all valid outlines. Put polygons in `contours`, secondary boxes in `extra_boxes`, and the optional full-resolution uint8 binary mask in `mask`. Detection metadata includes method, model, version, device and optional confidence. Pose reports box confidence. Seg62 reports the mean probability over positive pixels on the unpadded network grid. These scores are not calibrated across models.

For registry support add a reviewed architecture recipe and an explicit loader in `contentsonly.detectors.registry`. Keep model-specific inference outside the processing core. JSON cannot select an import path or execute a plugin.

## Local Seg62 export

Use only authorized local weights. The package excludes the graph and checkpoints.
In a separate export environment, run these commands from the checkout with a trusted directory containing the registered pair.

```bash
python -m pip install -e ".[export]"
python -m tools.export_seg62 --model-dir trusted-pair -o runtime-models/seg62.onnx
```

The exporter verifies the encoder and decoder digests, combines the frozen modules and checks the resulting FP32 graph (opset 18). It refuses to overwrite a file. The reference export used Python 3.14, torch 2.16.0+cpu, torchvision 0.29.2+cpu, Ultralytics 8.4.253, onnx 1.24.0 and onnxscript 0.7.2. Different exporters can change the bytes. Review a new graph and register a separate manifest if the digest differs.

In the CPU environment, install `.[onnx]` or `.[gui,onnx]` and run the following checks.

```bash
contentsonly doctor --model-dir runtime-models --verify-models
contentsonly analyze page.jpg --model-dir runtime-models --model seg62-onnx --strict --json
```

The graph takes one float32 RGB tensor of shape [1,3,384,384] with centered padding and values divided by 255. Its single float32 [1,1,384,384] output contains sigmoid probabilities. The adapter runs the CPU provider, removes padding, resizes the map and applies the same mask and outline logic as the torch adapter. The graph must be self-contained. No training packages or ONNX exporter are required for inference.
