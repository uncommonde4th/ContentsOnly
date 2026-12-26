"""Export the verified Seg62 checkpoint pair as one fixed-shape CPU graph."""
import argparse
import hashlib
from pathlib import Path

import onnx
import torch

from contentsonly.detectors.paper import SIZE
from contentsonly.detectors.registry import Registry
from contentsonly.detectors.segmentation import PaperNetwork
from contentsonly.io.safe_output import publish


def export(model_dir: Path, output: Path) -> None:
    """Check both input hashes and publish only a validated single-file model."""
    if output.suffix.lower() != ".onnx":
        raise ValueError("Expected an .onnx output")
    files = Registry(model_dir).checked_files("seg62")
    network = PaperNetwork(files, "cpu").eval()

    def write(path):
        with torch.no_grad():
            program = torch.onnx.export(
                network, (torch.zeros(1, 3, SIZE, SIZE),), dynamo=True, opset_version=18,
                input_names=["image"], output_names=["probability"], external_data=False,
            )
        model = program.model_proto
        # Exporter stack traces contain absolute paths from the build machine.
        for part in (model, model.graph, *model.graph.node, *model.graph.input,
                     *model.graph.output, *model.graph.value_info, *model.graph.initializer):
            part.ClearField("metadata_props")
            part.ClearField("doc_string")
        if any(onnx.external_data_helper.uses_external_data(t) for t in model.graph.initializer):
            raise ValueError("Unexpected external data")
        onnx.checker.check_model(model, full_check=True)
        path.write_bytes(model.SerializeToString(deterministic=True))

    publish(output, set(files.values()), False, write)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.model_dir, args.output)
