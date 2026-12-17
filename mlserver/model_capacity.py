"""Reserve estimated native model memory independently of inference admission."""

from dataclasses import dataclass
from threading import Lock
from typing import Literal

from .errors import ModelLoadError, ModelValidationError
from .settings import ModelMemoryEstimate, ModelSettings


class ModelCapacityExhausted(ModelLoadError):
    """A reservation failed because a currently owned budget is insufficient."""


@dataclass(frozen=True)
class MemoryUsage:
    """A management snapshot, not an observation of RSS or device allocation."""

    budget: int
    preparing: int
    resident: int
    recovery: int
    worker: int

    @property
    def reserved(self) -> int:
        return self.preparing + self.resident + self.recovery + self.worker


class MemoryReservation:
    """One model generation or worker's charge; duplicate completion is idempotent."""

    def __init__(
        self,
        capacity: "ModelCapacity",
        label: str,
        estimates: dict[str, ModelMemoryEstimate],
        replicas: int,
        phase: Literal["preparing", "recovery", "worker"],
        worker_overhead: dict[str, int] | None = None,
        *,
        registry_owned: bool = False,
    ) -> None:
        self._capacity = capacity
        self.label = label
        self.estimates = {
            key: estimate.model_copy() for key, estimate in estimates.items()
        }
        self.replicas = replicas
        self.phase: Literal["preparing", "resident", "recovery", "worker"] = phase
        self._released = False
        self._registry_owned = registry_owned
        self._pool_claimed = False
        self._pool_owner: object | None = None
        self._worker_overhead = dict(worker_overhead or {})

    def claim_for_pool(
        self, capacity: "ModelCapacity", replicas: int, owner: object
    ) -> None:
        """Transfer a fresh candidate to exactly one worker-pool load attempt."""
        with self._capacity._lock:
            if capacity is not self._capacity or replicas != self.replicas:
                raise ModelValidationError(
                    "Model memory reservation belongs to another allocation scope"
                )
            if self._released or self.phase != "preparing" or self._pool_claimed:
                raise ModelValidationError(
                    "Budgeted model loads require a fresh candidate"
                )
            self._pool_owner = owner
            self._pool_claimed = True

    def release_from_pool(self, owner: object) -> None:
        """Finish native cleanup; a registry owner still joins frontend cleanup."""
        with self._capacity._lock:
            if self._pool_owner is not owner:
                return
            self._pool_owner = None
            if not self._registry_owned:
                self._released = True
                self._capacity._reservations.discard(self)

    def retain_for_registry_cleanup(self) -> None:
        """Join the complete model unload before crediting native pool cleanup."""
        with self._capacity._lock:
            if not self._released:
                self._registry_owned = True

    def amounts(self) -> dict[str, int]:
        if self.phase == "worker":
            return dict(self._worker_overhead)
        amounts = {
            key: self.replicas
            * (
                estimate.preparation_bytes
                if self.phase == "recovery"
                else estimate.resident_bytes
                + estimate.execution_bytes
                + estimate.margin_bytes
                + (estimate.preparation_bytes if self.phase == "preparing" else 0)
            )
            for key, estimate in self.estimates.items()
        }
        if self.phase == "recovery":
            for key, amount in self._worker_overhead.items():
                amounts[key] = amounts.get(key, 0) + amount
        return amounts

    def finish_recovery(self) -> bool:
        """Retain process/context overhead after releasing replay temporaries."""
        with self._capacity._lock:
            if self._released:
                return False
            if self._worker_overhead:
                self.phase = "worker"
                return True
            self._released = True
            self._capacity._reservations.discard(self)
            return False

    def activate(self) -> None:
        """Transfer preparation to residency without spending capacity twice."""
        with self._capacity._lock:
            if not self._released and self.phase == "preparing":
                self.phase = "resident"
                self._registry_owned = False

    def release(self) -> None:
        """Release only after confirmed cleanup or terminal pool closure."""
        with self._capacity._lock:
            self._released = True
            self._registry_owned = False
            self._pool_owner = None
            self._capacity._reservations.discard(self)

    def check_settings(self, settings: ModelSettings) -> None:
        """Hooks may wrap a model, but cannot change its already promised costs."""
        if self.estimates != self._capacity.estimates(settings):
            raise ModelValidationError(
                "Load hooks cannot change reserved model memory requirements"
            )


class ModelCapacity:
    """One server's allocation ledger, shared by all its inference pools.

    All resources are checked and charged in one short critical section. Native
    work and cleanup never run under that lock. Missing estimates fail closed
    when enabled. No memory discovery or management polling runs on prediction.
    """

    def __init__(self, budgets: dict[str, int]) -> None:
        if any(
            not isinstance(key, str)
            or not key.strip()
            or type(amount) is not int
            or amount <= 0
            for key, amount in budgets.items()
        ):
            raise ValueError("Model memory budgets require named positive byte amounts")
        self.budgets = dict(budgets)
        self._lock = Lock()
        self._reservations: set[MemoryReservation] = set()

    @property
    def enabled(self) -> bool:
        return bool(self.budgets)

    def estimates(self, settings: ModelSettings) -> dict[str, ModelMemoryEstimate]:
        raw_estimates = (
            settings.parameters.memory_requirements if settings.parameters else {}
        )
        if not self.enabled:
            return {}
        if not isinstance(raw_estimates, dict) or not raw_estimates:
            raise ModelValidationError(
                f"Model {settings.name!r} requires measured memory_requirements"
            )
        estimates: dict[str, ModelMemoryEstimate] = {}
        for key, value in raw_estimates.items():
            if not isinstance(key, str) or not key.strip():
                raise ModelValidationError(
                    "Model memory allocations require nonempty string keys"
                )
            if not isinstance(value, ModelMemoryEstimate):
                try:
                    value = ModelMemoryEstimate.model_validate(value)
                except Exception as error:
                    raise ModelValidationError(
                        f"Invalid model memory estimate for allocation {key!r}"
                    ) from error
            values = value.model_dump()
            if (
                type(values["resident_bytes"]) is not int
                or values["resident_bytes"] <= 0
                or any(
                    type(values[field]) is not int or values[field] < 0
                    for field in (
                        "preparation_bytes",
                        "execution_bytes",
                        "margin_bytes",
                    )
                )
            ):
                raise ModelValidationError(
                    f"Invalid model memory estimate for allocation {key!r}"
                )
            estimates[key] = value
        unknown = estimates.keys() - self.budgets.keys()
        if unknown:
            raise ModelValidationError(
                f"Unknown model memory allocations: {sorted(unknown)}"
            )
        return estimates

    def reserve(
        self,
        settings: ModelSettings,
        replicas: int = 1,
        *,
        pool: str = "main",
        registry_owned: bool = False,
    ) -> MemoryReservation | None:
        """Reserve each replica's peak; registry ownership covers its full cleanup."""
        if type(replicas) is not int or replicas < 0:
            raise ValueError("Model memory replicas must be a nonnegative integer")
        if not self.enabled or not replicas:
            return None
        reservation = MemoryReservation(
            self,
            f"{pool}:{settings.name}:{settings.version or ''}",
            self.estimates(settings),
            replicas,
            "preparing",
            registry_owned=registry_owned,
        )
        return self._acquire(reservation)

    def reserve_workers(
        self, overhead: dict[str, int], count: int, pool: str
    ) -> list[MemoryReservation | None]:
        """Reserve initial worker overhead atomically before spawning."""
        if type(count) is not int or count < 0:
            raise ValueError("Worker count must be a nonnegative integer")
        amounts = self._worker_amounts(overhead)
        if not self.enabled or not amounts:
            return [None] * count
        reservations = [
            MemoryReservation(self, pool, {}, 1, "worker", amounts)
            for _ in range(count)
        ]
        self._acquire_many(reservations)
        return list(reservations)

    def reserve_recovery(
        self,
        models: list[ModelSettings],
        pool: str,
        worker_overhead: dict[str, int] | None = None,
    ) -> MemoryReservation | None:
        """Reserve worker overhead and replay temporaries together before spawn.

        A stopped worker's slot stays promised to its replacement. Recovery can
        reuse that slot only after confirmed exit. Sum temporary costs across
        replayed models conservatively, even though replay itself is sequential.
        """
        overhead = self._worker_amounts(worker_overhead or {})
        if not self.enabled or (not models and not overhead):
            return None
        combined: dict[str, ModelMemoryEstimate] = {}
        for settings in models:
            for key, estimate in self.estimates(settings).items():
                if key not in combined:
                    combined[key] = estimate.model_copy(update={"preparation_bytes": 0})
                combined[key] = combined[key].model_copy(
                    update={
                        "preparation_bytes": combined[key].preparation_bytes
                        + estimate.preparation_bytes
                    }
                )
        return self._acquire(
            MemoryReservation(self, pool, combined, 1, "recovery", overhead)
        )

    def _worker_amounts(self, overhead: dict[str, int]) -> dict[str, int]:
        if any(type(value) is not int or value < 0 for value in overhead.values()):
            raise ModelValidationError(
                "Worker memory overhead must be nonnegative integer bytes"
            )
        return {key: value for key, value in overhead.items() if value}

    def _acquire(self, reservation: MemoryReservation) -> MemoryReservation:
        self._acquire_many([reservation])
        return reservation

    def _acquire_many(self, reservations: list[MemoryReservation]) -> None:
        with self._lock:
            used = {key: 0 for key in self.budgets}
            for owned in self._reservations:
                for key, amount in owned.amounts().items():
                    used[key] += amount
            required: dict[str, int] = {}
            for reservation in reservations:
                for key, amount in reservation.amounts().items():
                    if type(amount) is not int or amount < 0:
                        raise ModelValidationError(
                            "Model memory reservations require nonnegative integer "
                            "byte amounts"
                        )
                    if key not in used:
                        raise ModelValidationError(
                            f"Unknown worker memory allocation: {key!r}"
                        )
                    required[key] = required.get(key, 0) + amount
            for key, amount in required.items():
                if used[key] + amount > self.budgets[key]:
                    raise ModelCapacityExhausted(
                        f"Model memory capacity exhausted for {key!r}: "
                        f"{used[key]} reserved + {amount} requested exceeds "
                        f"{self.budgets[key]} bytes"
                    )
            self._reservations.update(reservations)

    def snapshot(self) -> dict[str, MemoryUsage]:
        """Return atomic allocation totals for management and metrics only."""
        with self._lock:
            totals = {
                key: {"preparing": 0, "resident": 0, "recovery": 0, "worker": 0}
                for key in self.budgets
            }
            for owned in self._reservations:
                for key, amount in owned.amounts().items():
                    totals[key][owned.phase] += amount
            return {
                key: MemoryUsage(budget, **totals[key])
                for key, budget in self.budgets.items()
            }
