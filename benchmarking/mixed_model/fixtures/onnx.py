"""Generate two fixed ONNX artifacts and a reproducible correctness scenario."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper


from .common import create_repository, write_scenario


def generate(directory: Path, cuda: bool, width: int = 2048) -> None:
    repo = create_repository(directory)
    models = []
    for name, multiplier in (("w1-a", 2), ("w1-b", 3)):
        folder = repo / name
        folder.mkdir()

        def tensor(n: str):
            return helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, width])

        weights = numpy_helper.from_array(
            np.eye(width, dtype=np.float32) * multiplier, "W"
        )
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "W"], ["y"])],
            name,
            [tensor("x")],
            [tensor("y")],
            [weights],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 9
        artifact = model.SerializeToString()
        (folder / "model.onnx").write_bytes(artifact)
        extra = {
            "providers": ["CPUExecutionProvider"],
            "session_options": {"intra_op_num_threads": 1, "inter_op_num_threads": 1},
        }
        if cuda:
            extra.update(
                providers=["CUDAExecutionProvider"],
                provider_options={"device_id": 0},
                session_config_entries={"session.disable_cpu_ep_fallback": "1"},
            )
        settings = {
            "name": name,
            "implementation": "mlserver_onnx.OnnxModel",
            "parameters": {"uri": "model.onnx", "version": "1", "extra": extra},
        }
        (folder / "model-settings.json").write_text(json.dumps(settings))
        values = [float(i % 11 - 5) for i in range(width)]
        models.append(
            dict(
                name=name,
                version="1",
                artifact_sha256=hashlib.sha256(artifact).hexdigest(),
                start_s=0 if name == "w1-a" else 3,
                request={
                    "outputs": [{"name": "y"}],
                    "inputs": [
                        dict(name="x", shape=[1, width], datatype="FP32", data=values)
                    ],
                },
                expected=[
                    dict(
                        name="y",
                        shape=[1, width],
                        datatype="FP32",
                        data=[x * multiplier for x in values],
                    )
                ],
            )
        )
    packages = ["mlserver", "mlserver-onnx", "onnx"]
    packages.extend(importlib.metadata.packages_distributions().get("onnxruntime", []))
    write_scenario(
        directory,
        models,
        deployment={
            "workers": 1,
            "execution_options": extra,
            "tensor_width": width,
            "packages": {n: importlib.metadata.version(n) for n in packages},
        },
    )


def main() -> None:
    """Generate a reproducible fixture from the command line."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--cuda", action="store_true")
    args = cli.parse_args()
    generate(args.directory, args.cuda)


if __name__ == "__main__":
    main()
