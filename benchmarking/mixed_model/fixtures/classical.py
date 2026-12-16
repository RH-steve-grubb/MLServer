"""Generate deterministic tree-ensemble fixtures for preparation comparisons.

These fixtures exercise the actual serialized formats accepted by each runtime.
Use the same generated directory for baseline and candidate trials. This is a
synthetic loading workload, not a production sizing model.
"""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from mlserver.codecs import NumpyCodec

from .common import create_repository, write_scenario

RUNTIMES = {
    "sklearn": ("mlserver_sklearn.SKLearnModel", "model.joblib", "FP64"),
    "xgboost": ("mlserver_xgboost.XGBoostModel", "model.json", "FP32"),
    "lightgbm": ("mlserver_lightgbm.LightGBMModel", "model.bst", "FP64"),
}


def generate(directory: Path, runtimes: list[str], trees: int = 512) -> None:
    """Write two distinct model artifacts and a fixed-arrival scenario."""
    if len(runtimes) != 2 or trees < 1:
        raise ValueError("Specify two runtimes and a positive tree count")
    repo = create_repository(directory)
    rng = np.random.default_rng(17)
    inputs = rng.normal(size=(2048, 8)).astype(np.float32)
    labels = inputs[:, 0] * inputs[:, 1] + np.sin(inputs[:, 2]) + inputs[:, 3] ** 2
    query = inputs[:1].copy()
    targets = []
    packages = {"mlserver": importlib.metadata.version("mlserver")}
    for index, runtime in enumerate(runtimes):
        implementation, filename, datatype = RUNTIMES[runtime]
        name = "w1-a" if index == 0 else "w1-b"
        count = 8 if index == 0 else trees
        folder = repo / name
        folder.mkdir()
        artifact = folder / filename
        y = labels + index * 3
        if runtime == "sklearn":
            import joblib
            from sklearn.ensemble import RandomForestRegressor

            model = RandomForestRegressor(
                n_estimators=1, max_depth=8, n_jobs=1, random_state=17
            ).fit(inputs, y)
            model.estimators_ = [deepcopy(model.estimators_[0]) for _ in range(count)]
            model.n_estimators = count
            joblib.dump(model, artifact, compress=0)
            expected = model.predict(query)
            packages["scikit-learn"] = importlib.metadata.version("scikit-learn")
            packages["joblib"] = importlib.metadata.version("joblib")
        elif runtime == "xgboost":
            import xgboost as xgb

            model = xgb.XGBRegressor(
                n_estimators=count,
                max_depth=8,
                n_jobs=1,
                random_state=17,
                learning_rate=0.03,
                objective="reg:squarederror",
            ).fit(inputs, y)
            model.save_model(artifact)
            expected = model.predict(query)
            packages["xgboost"] = importlib.metadata.version("xgboost")
        else:
            import lightgbm as lgb

            model = lgb.train(
                {
                    "objective": "regression",
                    "num_threads": 1,
                    "verbosity": -1,
                    "seed": 17,
                    "num_leaves": 127,
                    "learning_rate": 0.03,
                },
                lgb.Dataset(inputs, label=y),
                num_boost_round=count,
            )
            model.save_model(artifact)
            expected = model.predict(query, num_threads=1)
            packages["lightgbm"] = importlib.metadata.version("lightgbm")
        encoded = NumpyCodec.encode_output(name="predict", payload=expected)
        shape = encoded.shape
        settings = {
            "name": name,
            "implementation": implementation,
            "inputs": [{"name": "x", "datatype": "FP32", "shape": [1, 8]}],
            "outputs": [{"name": "predict", "datatype": datatype, "shape": shape}],
            "parameters": {"uri": filename, "version": "1", "extra": {}},
        }
        (folder / "model-settings.json").write_text(json.dumps(settings, indent=2))
        targets.append(
            dict(
                name=name,
                version="1",
                artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                start_s=0 if index == 0 else 3,
                request={
                    "inputs": [
                        dict(
                            name="x",
                            shape=[1, 8],
                            datatype="FP32",
                            data=query.ravel().tolist(),
                        )
                    ],
                    "outputs": [{"name": "predict"}],
                },
                expected=[encoded.model_dump(mode="json", exclude_none=True)],
            )
        )
    write_scenario(
        directory,
        targets,
        deployment={
            "workers": 1,
            "runtimes": runtimes,
            "trees": [8, trees],
            "native_threads": 1,
            "packages": packages,
        },
    )


def main() -> None:
    """Generate a reproducible fixture from the command line."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--runtimes", nargs=2, choices=RUNTIMES, required=True)
    cli.add_argument("--trees", type=int, default=512)
    args = cli.parse_args()
    generate(args.directory, args.runtimes, args.trees)


if __name__ == "__main__":
    main()
