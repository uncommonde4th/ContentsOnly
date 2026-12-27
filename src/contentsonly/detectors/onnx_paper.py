"""CPU inference for trusted single-file Seg62 probability graphs."""
import numpy as np

from .offline import load_ort
from .paper import SIZE, finish, prepare


class OnnxPaperDetector:
    """Load one verified graph and reuse the session for sequential images."""

    def __init__(self, graph: bytes):
        ort = load_ort()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(graph, sess_options=options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        for nodes, channels in ((inputs, 3), (outputs, 1)):
            if (len(nodes) != 1 or nodes[0].type != "tensor(float)"
                    or nodes[0].shape != [1, channels, SIZE, SIZE]):
                raise ValueError(f"Expected one float32 tensor [1,{channels},{SIZE},{SIZE}]")
        self.input = inputs[0].name

    def detect(self, image):
        data, geometry = prepare(image)
        output, = self.session.run(None, {self.input: np.ascontiguousarray(data)})
        if (output.shape != (1, 1, SIZE, SIZE) or output.dtype != np.float32
                or not np.isfinite(output).all() or output.min() < 0 or output.max() > 1):
            raise ValueError("Invalid paper probabilities")
        return finish(output[0, 0], geometry)
