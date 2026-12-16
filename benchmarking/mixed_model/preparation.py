"""Compare synchronous native preparation, a bounded helper and named pools.

Run from the checkout with Poetry. Artifacts, settings, SQLite, logs and reports
are retained per trial. Each runtime's REST/gRPC trials use identical fixtures.
"""

import argparse
import json
import os
import signal
import shutil
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen


def cpu_sample() -> dict:
    """Read the current cgroup's CPU counters when Linux exposes them."""
    root = Path("/sys/fs/cgroup")
    try:
        membership = Path("/proc/self/cgroup").read_text().splitlines()
        candidates = [
            root / line[3:].lstrip("/") / "cpu.stat"
            for line in membership
            if line.startswith("0::")
        ]
        for path in [*candidates, root / "cpu.stat"]:
            if path.is_file():
                return {
                    "source": str(path),
                    "values": {
                        key: int(value)
                        for key, value in (
                            line.split() for line in path.read_text().splitlines()
                        )
                    },
                }
    except (OSError, ValueError):
        pass
    return {"source": None, "values": {}}


def process_sample(server_pid: int) -> list[dict]:
    """Sample server/child identities and PSS after the workload."""
    pending = [server_pid]
    samples = []
    while pending:
        pid = pending.pop()
        root = Path("/proc") / str(pid)
        try:
            command = (root / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            pending.extend(
                int(value)
                for value in (root / "task" / str(pid) / "children").read_text().split()
            )
            pss = next(
                int(line.split()[1]) * 1024
                for line in (root / "smaps_rollup").read_text().splitlines()
                if line.startswith("Pss:")
            )
            role = (
                "server"
                if pid == server_pid
                else (
                    "resource_tracker"
                    if "resource_tracker" in command
                    else "worker" if "spawn_main" in command else "child"
                )
            )
            samples.append({"pid": pid, "role": role, "pss_bytes": pss})
        except (OSError, StopIteration, ValueError):
            samples.append({"pid": pid, "pss_bytes": None})
    return samples


def _configure_trial(
    trial: Path, provider: str, repeat: int, mode: str, fixture: Path | None
) -> dict[str, str]:
    """Generate/copy fixtures and record the effective comparison configuration."""
    command = [
        sys.executable,
        "-m",
        "benchmarking.mixed_model.fixtures.onnx",
        str(trial),
    ]
    if provider == "cuda":
        command.append("--cuda")
    if fixture is None:
        subprocess.run(command, check=True, timeout=60)
    else:
        if provider != "cpu":
            raise ValueError("Custom fixture comparisons require --providers cpu")
        shutil.copytree(fixture, trial)
    repo = trial / "models"
    settings = json.loads((repo / "settings.json").read_text())
    settings.update(
        http_port=18080,
        grpc_port=18081,
        metrics_port=18082,
        environments_dir=str(trial / "env"),
        metrics_dir=str(trial / "metrics"),
    )
    (repo / "settings.json").write_text(json.dumps(settings))
    scenario_path = trial / "scenario.json"
    scenario = json.loads(scenario_path.read_text())
    environment = os.environ.copy()
    if fixture is not None:
        thread_environment = {
            "OMP_NUM_THREADS": "1",
            "OMP_THREAD_LIMIT": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        environment.update(thread_environment)
        scenario["deployment"]["thread_environment"] = thread_environment
    scenario["deployment"].update(
        preparation_mode=mode,
        repeat=repeat,
        inference_workers=3 if mode == "groups" else 1,
    )
    scenario_path.write_text(json.dumps(scenario, indent=2))
    for target in scenario["models"]:
        model = target["name"]
        root = repo.resolve()
        path = (root / model / "model-settings.json").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Model settings escape the trial repository: {model}")
        model_settings = json.loads(path.read_text())
        parameters = model_settings["parameters"]
        parameters["preparation_thread"] = mode == "thread"
        if mode == "groups":
            parameters["inference_pool_gid"] = model
        path.write_text(json.dumps(model_settings))
    return environment


def _wait_for_server(server: subprocess.Popen, trial: Path) -> None:
    """Require a live listener from the newly launched server."""
    deadline = time.monotonic() + 60
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited: {trial}")
        try:
            with urlopen(
                "http://localhost:18080/v2/health/live",
                timeout=1,
            ):
                break
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Server startup: {trial}")
            time.sleep(0.1)


def _run_workload(
    trial: Path, protocol: str, environment: dict[str, str], server_pid: int
) -> None:
    """Run the common workload and retain the same resource measurement interval."""
    address = "http://localhost:18080" if protocol == "rest" else "localhost:18081"
    with (trial / "client.log").open("w") as client:
        cpu_before = cpu_sample()
        interval_start = time.monotonic()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarking.mixed_model.run",
                str(trial / "scenario.json"),
                str(trial / "run.sqlite"),
                "--protocol",
                protocol,
                "--address",
                address,
                "--local-resources",
            ],
            stdout=client,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=90,
            env=environment,
        )
        interval_end = time.monotonic()
        cpu_after = cpu_sample()
        (trial / "resources.json").write_text(
            json.dumps(
                {
                    "interval_s": interval_end - interval_start,
                    "cpu_before": cpu_before,
                    "cpu_after": cpu_after,
                    "cpu_delta": {
                        key: value - cpu_before["values"][key]
                        for key, value in cpu_after["values"].items()
                        if key in cpu_before["values"]
                    },
                    "processes": process_sample(server_pid),
                    "scope": "cgroup includes client and driver; PSS after workload",
                },
                indent=2,
            )
        )


def _stop_server(server: subprocess.Popen) -> None:
    """Stop the server process group, escalating at the existing deadlines."""
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        server.wait(timeout=75)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=10)


def _run_trial(
    trial: Path,
    provider: str,
    protocol: str,
    repeat: int,
    mode: str,
    fixture: Path | None,
) -> None:
    """Own one fresh server and its files through success or workload failure."""
    environment = _configure_trial(trial, provider, repeat, mode, fixture)
    with (trial / "server.log").open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from mlserver.cli import main; main()",
                "start",
                str(trial / "models"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )
        try:
            _wait_for_server(server, trial)
            _run_workload(trial, protocol, environment, server.pid)
        finally:
            _stop_server(server)
    print(trial.name, flush=True)


def run(
    output: Path,
    repeats: int,
    providers: list[str],
    protocols: list[str],
    fixture: Path | None = None,
    modes: list[str] | None = None,
) -> None:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    output.mkdir(parents=True, exist_ok=False)
    for provider in providers:
        for protocol in protocols:
            for repeat in range(repeats):
                # Reverse alternate blocks to reduce ordering bias.
                trial_modes = list(modes or ["shared", "thread", "groups"])
                if repeat % 2:
                    trial_modes.reverse()
                for mode in trial_modes:
                    trial = output / f"{provider}-{protocol}-{repeat}-{mode}"
                    _run_trial(trial, provider, protocol, repeat, mode, fixture)


def report(output: Path) -> None:
    """Regenerate complete per-trial evidence with the mixed-model reporter."""
    trials = {}
    for path in sorted(output.glob("*/run.sqlite")):
        result = subprocess.run(
            [sys.executable, "-m", "benchmarking.mixed_model.report", str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(result.stdout)
        if summary["status"] != "complete":
            raise RuntimeError(f"Incomplete trial: {path}")
        if any(action["status"] != action["expected"] for action in summary["actions"]):
            raise RuntimeError(f"Unexpected lifecycle result: {path}")
        for model in summary["models"]:
            window = model["windows"]["all"]
            # Saturation is evidence, not an implicit throughput threshold.
            allowed = {
                "correct",
                "generator_full",
                "generator_late",
                "deadline",
                "rejected",
            }
            if (
                not window["outcomes"].get("correct")
                or set(window["outcomes"]) - allowed
            ):
                raise RuntimeError(
                    f"Unverified target or unexpected errors: {path}: {model}"
                )
        trials[path.parent.name] = summary
    if not trials:
        raise ValueError("No trial databases found")
    (output / "results.json").write_text(json.dumps(trials, indent=2) + "\n")


def main() -> None:
    """Run comparisons or regenerate reports from retained trials."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument(
        "--providers", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"]
    )
    cli.add_argument(
        "--protocols", nargs="+", choices=["rest", "grpc"], default=["rest", "grpc"]
    )
    cli.add_argument("--report-only", action="store_true")
    cli.add_argument(
        "--fixture", type=Path, help="Reuse a generated CPU model/scenario directory"
    )
    cli.add_argument("--modes", nargs="+", choices=["shared", "thread", "groups"])
    args = cli.parse_args()
    if not args.report_only:
        run(
            args.output.resolve(),
            args.repeats,
            args.providers,
            args.protocols,
            args.fixture,
            args.modes,
        )
    report(args.output.resolve())


if __name__ == "__main__":
    main()
