"""Profile native preparation phases separately from serving comparisons.

Accepts a trial directory from benchmarking.mixed_model.preparation.
Timings include profiler overhead and nested stages overlap; do not sum them or
compare them with serving latencies. Native session construction includes native
optimization/allocation.
"""

import argparse
import asyncio
import cProfile
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
import pstats
from time import perf_counter
from typing import Any, Callable
from unittest.mock import patch

import numpy as np

from mlserver.settings import ModelSettings
from mlserver.types import InferenceRequest


def profile_classical(
    trial: Path, name: str, settings: ModelSettings, repeats: int
) -> list[dict[str, Any]]:
    """Keep each native loader unchanged; opaque native phases stay combined."""
    if settings.parameters is None or settings.parameters.uri is None:
        raise ValueError("The fixture must specify a model artifact URI")
    artifact = trial / "models" / name / settings.parameters.uri
    scenario = json.loads((trial / "scenario.json").read_text())
    target = next(model for model in scenario["models"] if model["name"] == name)
    request = InferenceRequest.model_validate(target["request"])
    observations = []
    for repeat in range(repeats):
        model = settings.implementation(settings.model_copy(deep=True))
        profiler = cProfile.Profile()
        start = perf_counter()
        result = profiler.runcall(getattr(model, "_prepare"), str(artifact))
        total_ms = (perf_counter() - start) * 1000
        try:
            setattr(model, "_model", result.take())
            execution_ms = []
            for _ in range(4):
                start = perf_counter()
                response = asyncio.run(model.predict(request.model_copy(deep=True)))
                execution_ms.append((perf_counter() - start) * 1000)
                for actual, expected in zip(response.outputs, target["expected"]):
                    assert actual.name == expected["name"]
                    assert actual.shape == expected["shape"]
                    np.testing.assert_allclose(
                        actual.data.root, expected["data"], rtol=1e-5, atol=1e-6
                    )
            native = getattr(pstats.Stats(profiler), "stats")
            stages = []
            for (filename, line, function), values in native.items():
                if function in ("load", "load_model", "__init__") or (
                    "_io." in function and "read" in function
                ):
                    stages.append(
                        {
                            "file": filename,
                            "line": line,
                            "function": function,
                            "self_ms": values[2] * 1000,
                            "inclusive_ms": values[3] * 1000,
                        }
                    )
            observations.append(
                dict(
                    repeat=repeat,
                    total_preparation_ms=total_ms,
                    stages=stages,
                    first_execution_ms=execution_ms[0],
                    subsequent_execution_ms=execution_ms[1:],
                    artifact_bytes=artifact.stat().st_size,
                    implementation=settings.implementation.__module__,
                    native_phase_scope=(
                        "Native parsing, construction and allocation remain combined "
                        "where the library exposes no separate calls. File-read self "
                        "time covers Python-visible reads only. Inclusive stages "
                        "overlap. Execution includes asyncio runner overhead."
                    ),
                    loader_warmup="none; first execution is a separate probe",
                )
            )
        finally:
            result.discard()
            asyncio.run(model.unload())
    return observations


def profile(trial: Path, name: str, repeats: int) -> list[dict[str, Any]]:
    """Measure the unchanged loader and verify a representative first execution."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    settings = ModelSettings.model_validate_json(
        (trial / "models" / name / "model-settings.json").read_text()
    )
    if settings.implementation.__module__.split(".")[0] != "mlserver_onnx":
        return profile_classical(trial, name, settings, repeats)
    import onnx
    from mlserver_onnx import OnnxModel
    from mlserver_onnx import onnx as runtime

    scenario = json.loads((trial / "scenario.json").read_text())
    target = next(model for model in scenario["models"] if model["name"] == name)
    artifact = trial / "models" / name / "model.onnx"
    observations = []
    for repeat in range(repeats):
        phases: dict[str, list[float]] = {}

        def timed(label: str, operation: Callable) -> Callable:
            @wraps(operation)
            def run(*args: Any, **kwargs: Any) -> Any:
                start = perf_counter()
                try:
                    return operation(*args, **kwargs)
                finally:
                    phases.setdefault(label, []).append((perf_counter() - start) * 1000)

            return run

        model = OnnxModel(settings.model_copy(deep=True))
        profiler = cProfile.Profile()
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    onnx,
                    "_load_bytes",
                    timed("artifact_reads_ms", getattr(onnx, "_load_bytes")),
                )
            )
            stack.enter_context(
                patch.object(
                    runtime.ort,
                    "InferenceSession",
                    timed(
                        "session_construction_allocation_ms",
                        runtime.ort.InferenceSession,
                    ),
                )
            )
            stack.enter_context(
                patch.object(
                    runtime,
                    "_extract_metadata",
                    timed("metadata_inclusive_ms", runtime._extract_metadata),
                )
            )
            stack.enter_context(
                patch.object(
                    runtime,
                    "CudaGraphSession",
                    timed("graph_buffer_setup_ms", runtime.CudaGraphSession),
                )
            )
            start = perf_counter()
            result = profiler.runcall(model._prepare, str(artifact))
            total_ms = (perf_counter() - start) * 1000
        try:
            native = getattr(pstats.Stats(profiler), "stats")
            phases["protobuf_parse_self_ms"] = [
                sum(
                    values[2] * 1000
                    for (_, _, function), values in native.items()
                    if "ParseFromString" in function
                )
            ]
            phases["protobuf_serialization_self_ms"] = [
                sum(
                    values[2] * 1000
                    for (_, _, function), values in native.items()
                    if "SerializeToString" in function
                )
            ]
            providers = result.session.get_providers()
            options = result.session.get_provider_options()
            requested = (
                (settings.parameters.extra or {}).get("providers", [])
                if settings.parameters
                else []
            )
            if requested and requested[0] == "CUDAExecutionProvider":
                if not providers or providers[0] != "CUDAExecutionProvider":
                    raise RuntimeError("CUDA profile did not initialize CUDA")
            feed = {
                item["name"]: np.asarray(item["data"], dtype=np.float32).reshape(
                    item["shape"]
                )
                for item in target["request"]["inputs"]
            }
            names = [item["name"] for item in target["expected"]]
            execution_ms = []
            for _ in range(4):
                start = perf_counter()
                outputs = result.session.run(names, feed, result.run_options)
                execution_ms.append((perf_counter() - start) * 1000)
                for actual, expected in zip(outputs, target["expected"]):
                    np.testing.assert_allclose(
                        actual, np.asarray(expected["data"]).reshape(expected["shape"])
                    )
            observations.append(
                dict(
                    repeat=repeat,
                    total_preparation_ms=total_ms,
                    phases=phases,
                    first_execution_ms=execution_ms[0],
                    subsequent_execution_ms=execution_ms[1:],
                    providers=providers,
                    provider_options=options,
                    metadata={
                        key: [tensor.model_dump() for tensor in values]
                        for key, values in result.metadata.items()
                    },
                    loader_warmup="none; first execution is a separate probe",
                )
            )
        finally:
            result.discard()
    return observations


def main() -> None:
    """Profile a retained comparison trial from the command line."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("--model", default="w1-b")
    cli.add_argument("--repeats", type=int, default=3)
    args = cli.parse_args()
    print(json.dumps(profile(args.trial.resolve(), args.model, args.repeats), indent=2))


if __name__ == "__main__":
    main()
