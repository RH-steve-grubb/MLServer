"""Shared repository and scenario construction for native benchmark fixtures."""

import json
from pathlib import Path


def create_repository(directory: Path) -> Path:
    """Create a fresh repository with the benchmark's single-worker baseline."""
    directory.mkdir(parents=True, exist_ok=False)
    repo = directory / "models"
    repo.mkdir()
    (repo / "settings.json").write_text(
        json.dumps({"load_models_at_startup": False, "parallel_workers": 1})
    )
    return repo


def write_scenario(directory: Path, models: list[dict], deployment: dict) -> None:
    """Write the common fixed-arrival workload without changing native fixtures."""
    scenario = dict(
        rate=60,
        duration_s=6,
        warmup_s=1,
        concurrency=8,
        deadline_s=2,
        seed=17,
        models=models,
        initial_load=["w1-a"],
        deployment=deployment,
        actions=[{"at_s": 1, "operation": "load", "model": "w1-b"}],
    )
    (directory / "scenario.json").write_text(json.dumps(scenario, indent=2))
