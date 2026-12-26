# Processing report schema 1

The `crop`, `batch`, `resume` and `analyze` commands produce the same UTF-8 JSON processing document. Use `--json` for stdout, `--report PATH` for safe file publication, or both. Treat all paths and messages as untrusted data. A report is an observation of one run, with no authority to save a proposal, replace an original or resume a session.

## Envelope

| Field | Type and contract |
|---|---|
| schema_version | Integer 1. Reject unknown schema versions and tolerate extra fields |
| contentsonly_version | Installed package version string |
| command | crop, batch or analyze |
| started_at, finished_at | ISO 8601 timestamps in UTC with offset |
| duration_seconds | Finite nonnegative elapsed seconds from a monotonic clock, excluding report publication |
| completed | True when traversal reached its end, including runs with per-file failures. False on interrupted or aborted traversal |
| exit_code, error | Process return code and nullable command-level error message |
| configuration | Requested source, output and model directory, model ID, device, strict, safe and JPEG quality. Unspecified paths can be null |
| summary | Counts for completed records and actual model and fallback frequencies |
| items | Ordered array of per-file records. An interrupted run may contain only a prefix |

Before a run starts, argument and path errors can return a smaller envelope containing `completed=false`, `exit_code` and `error`. The models and doctor commands return separate inventory documents with command, package version, detector list, model paths and manifest errors. Doctor also supplies platform, packages and device availability. Model verification values are `not_run`, `not_installed`, `passed` or `failed`.

## File records

- `source` is the input path. `output` is the actual published path, null for all other actions.
- `source_size` is [width, height]. `bounds` is [left, top, right, bottom] in the decoded, EXIF-oriented raster. Both may be null. Origin is the top left. x increases rightward and y downward. Right and bottom are excluded. Add left and top to output coordinates to recover oriented source coordinates. Reversing EXIF orientation is a separate operation.
- `status` is the API image decision. Values are `cropped`, `unchanged`, `not_found`, `needs_review`, `failed` or null if processing never began. Bounds for review are a proposal only.
- `action` is the API file action. Values are `saved`, `not_requested` (analysis of an accepted crop), `withheld` (review), `skipped` (unchanged or missing document), `conflict` or `failed`. For example, an encoding error may leave status cropped and action failed.
- `model`, `model_version` and `device` describe the actual detector, when known. `confidence` is a nullable finite number. Confidence is detector-specific. Nonfinite values become null.
- `diagnostics` is the ordered list of code and message objects. `fallbacks` selects switch events from that list. `review_reasons` contains decision codes for review without switch events. Use codes for automation. No pixels, masks or model weights are included.

Summary fields are `total`, `cropped`, `unchanged`, `not_found`, `needs_review`, `failed`, `saved`, `skipped`, `conflicts`, `models` and `fallbacks`. Total counts records, including conflicts. Failed counts file actions. Models counts by detector name. Fallbacks counts by message or code. Counts for image decisions and file actions overlap. Never add them together to compute the total.

## Synthetic analysis

```json
{
  "schema_version": 1,
  "contentsonly_version": "0.4.0a2",
  "command": "analyze",
  "started_at": "2026-01-02T12:00:00+00:00",
  "finished_at": "2026-01-02T12:00:00.100000+00:00",
  "duration_seconds": 0.1,
  "completed": true,
  "exit_code": 6,
  "error": null,
  "configuration": {
    "source": "page.png", "output": null, "model_dir": null,
    "model": "heuristics", "device": "cpu", "strict": false,
    "safe": true, "jpeg_quality": 95
  },
  "summary": {
    "total": 1, "cropped": 0, "unchanged": 0, "not_found": 0,
    "needs_review": 1, "failed": 0, "saved": 0, "skipped": 0,
    "conflicts": 0, "models": {"heuristics": 1}, "fallbacks": {}
  },
  "items": [{
    "source": "/example/page.png", "output": null, "source_size": [640, 480],
    "status": "needs_review", "action": "withheld", "bounds": [78, 0, 561, 462],
    "model": "heuristics", "model_version": "1", "device": "cpu", "confidence": null,
    "diagnostics": [{"code": "frame_edge", "message": ""}],
    "review_reasons": ["frame_edge"], "fallbacks": []
  }]
}
```

A synthetic conflict record before decoding looks like this.

```json
{
  "source": "/example/another.png", "output": null, "source_size": null,
  "status": null, "action": "conflict", "bounds": null,
  "model": null, "model_version": null, "device": null, "confidence": null,
  "diagnostics": [{"code": "output_conflict", "message": "/example/out/another.png"}],
  "review_reasons": [], "fallbacks": []
}
```

The optional item field `runtime` identifies the backend (`onnxruntime`, `torch`, `ultralytics` or `opencv`). It can be null for earlier records or when no detector ran. The summary includes counts by backend in `runtimes`.

## Sessions

Session runs include `session_id` and the frozen configuration, including `pose_dir` and optional calibration. A resume report covers the reconciled inventory visited during this invocation. Its saved count includes verified earlier outputs. A manually accepted full frame can have status `unchanged` and action `saved`. An interrupted run contains only visited records.

`session info --json` is a separate inspection document. It lists stored file IDs, names, SHA-256 hashes, proposals, decisions, records, verification issues and pending publications. It does not scan folders. Use `resume` to reconcile the disk state. Neither JSON format is accepted as a session.
