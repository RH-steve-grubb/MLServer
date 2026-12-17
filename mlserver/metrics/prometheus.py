import glob
import os
import asyncio
from collections.abc import Iterator

from aiofiles.os import remove
from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    generate_latest,
    CONTENT_TYPE_LATEST,
    values,
)
from prometheus_client.multiprocess import MultiProcessCollector, mark_process_dead
from fastapi import Request, Response, status

from ..settings import Settings
from ..inference_capacity import InferenceCapacity
from ..model_capacity import ModelCapacity
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

PROMETHEUS_MULTIPROC_DIR = "PROMETHEUS_MULTIPROC_DIR"


def configure_metrics(settings: Settings):
    if not settings.parallel_workers:
        return

    # Only configure prometheus multiprocess if metrics are enabled
    if not settings.metrics_endpoint:
        return

    # Re-set Prometheus' Value class to use the multiproc version.
    # Note that this workaround depends on initialising all metrics in a
    # lazy manner (i.e. not as global values)
    # https://github.com/prometheus/client_python/blob/781e3e1851d80a53732bb8102d5754cf9d68b3c1/prometheus_client/values.py#L126-L134
    os.makedirs(settings.metrics_dir, exist_ok=True)
    os.environ[PROMETHEUS_MULTIPROC_DIR] = settings.metrics_dir
    values.ValueClass = values.get_value_class()


async def _remove_if_exists(path: str):
    """Remove a file, ignoring if it doesn't exist."""
    try:
        await remove(path)
    except FileNotFoundError:
        pass


async def stop_metrics(settings: Settings, pid: int):
    if not settings.parallel_workers:
        return

    mark_process_dead(pid)
    pattern = os.path.join(settings.metrics_dir, f"*_{pid}.db")
    matching_files = glob.glob(pattern)
    # File may not exist if worker was cancelled during initialization
    # or already cleaned up by another process
    await asyncio.gather(*[_remove_if_exists(f) for f in matching_files])


class _InferenceCapacityCollector(Collector):
    def __init__(self, capacity: InferenceCapacity) -> None:
        self._capacity = capacity

    def collect(self) -> Iterator[Metric]:
        reserved, waiting, admitted, completed = self._capacity.snapshot()
        yield GaugeMetricFamily(
            "mlserver_inference_input_reserved_bytes",
            "Bytes reserved for inference input",
            value=reserved,
        )
        yield GaugeMetricFamily(
            "mlserver_inference_input_before_admission",
            "Input reservations that have not entered model inference",
            value=waiting,
        )
        yield GaugeMetricFamily(
            "mlserver_inference_outstanding",
            "Admitted logical inference requests still owned",
            value=admitted - completed,
        )
        yield CounterMetricFamily(
            "mlserver_inference_admitted",
            "Logical inference requests admitted",
            value=admitted,
        )
        yield CounterMetricFamily(
            "mlserver_inference_settled",
            "Logical inference requests whose ownership ended",
            value=completed,
        )


class _ModelCapacityCollector(Collector):
    def __init__(self, capacity: ModelCapacity) -> None:
        self._capacity = capacity

    def collect(self) -> Iterator[Metric]:
        snapshot = self._capacity.snapshot()
        budget = GaugeMetricFamily(
            "mlserver_model_memory_budget_bytes",
            "Configured model memory budgets",
            labels=["allocation"],
        )
        reserved = GaugeMetricFamily(
            "mlserver_model_memory_reserved_bytes",
            "Estimated memory still promised to model owners",
            labels=["allocation", "phase"],
        )
        for allocation, usage in snapshot.items():
            budget.add_metric([allocation], usage.budget)
            for phase in ("preparing", "resident", "recovery", "worker"):
                reserved.add_metric([allocation, phase], getattr(usage, phase))
        yield budget
        yield reserved


class PrometheusEndpoint:
    def __init__(self, settings: Settings):
        self._settings = settings
        configure_metrics(self._settings)
        self.inference_capacity: InferenceCapacity | None = None
        self.model_capacity: ModelCapacity | None = None

    @property
    def _registry(self) -> CollectorRegistry:
        if not self._settings.parallel_workers:
            return REGISTRY

        registry = CollectorRegistry()
        MultiProcessCollector(registry)

        return registry

    def handle_metrics(self, req: Request) -> Response:
        headers = {"Content-Type": CONTENT_TYPE_LATEST}
        output = generate_latest(self._registry)
        if self.inference_capacity is not None:
            # Frontend-only state is scraped directly, including when worker
            # metrics are collected from Prometheus multiprocess files.
            metrics = CollectorRegistry()
            metrics.register(_InferenceCapacityCollector(self.inference_capacity))
            output += generate_latest(metrics)
        if self.model_capacity is not None and self.model_capacity.enabled:
            metrics = CollectorRegistry()
            metrics.register(_ModelCapacityCollector(self.model_capacity))
            output += generate_latest(metrics)
        return Response(
            output,
            status_code=status.HTTP_200_OK,
            headers=headers,
        )
