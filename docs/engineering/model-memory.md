# Model memory reservations

Model memory budgets are optional, server-wide accounting for loading and
keeping native model copies. They apply to all four built-in runtimes and to
custom runtimes using the same registry lifecycle. Defaults remain unchanged.
These budgets are separate from [inference admission](../reference/settings.md#inference-admission-limits)
and the one-job [preparation helper](model-preparation.md).

Configure positive integer byte budgets in `settings.json`, or through the JSON
environment variable `MLSERVER_MODEL_MEMORY_BUDGETS`:

```json
{
  "parallel_workers": 1,
  "model_memory_budgets": {
    "pod-host": 1073741824
  },
  "model_memory_worker_overhead": {
    "pod-host": 134217728
  }
}
```

The names identify assigned allocations within this server. Pools using the same
host or GPU allocation must use the same identifier. A pool name or visible CUDA
device index does not identify a physical allocation. Different assigned devices
can have separate keys; a CPU-only model need not charge a GPU key. These keys
account for memory; existing provider/device settings still select execution.
Independent server processes and pods do not share a ledger. Use platform
allocations and headroom to manage their combined usage.

`model_memory_worker_overhead` reserves measured persistent process, context and
allocator bytes for each worker, including idle default-pool workers. Every pool
uses the same conservative per-worker allowances. Configure device-context costs
under the corresponding GPU allocation keys. A worker group reserves all initial
allowances atomically before spawning. These costs survive model unload and end
only after confirmed worker exit and parent queue retirement. Omitted worker
costs require separately provisioned fixed headroom for the maximum pool/worker
envelope. Main-process models have no worker allowance; their server process and
persistent allocators need fixed headroom. Both settings accept JSON environment
defaults with the `MLSERVER_` prefix and are fixed for the server lifetime.

When budgets are enabled, every model must supply nonempty measured
`parameters.memory_requirements` using known budget keys. Each entry supplies
all four integer byte amounts, measured **per native model copy**:

```json
{
  "name": "example",
  "implementation": "mlserver_onnx.OnnxModel",
  "parameters": {
    "uri": "model.onnx",
    "extra": {"providers": ["CPUExecutionProvider"]},
    "memory_requirements": {
      "pod-host": {
        "resident_bytes": 134217728,
        "preparation_bytes": 67108864,
        "execution_bytes": 33554432,
        "margin_bytes": 33554432
      }
    }
  }
}
```

These values illustrate configuration, not measured production defaults. This
CPU example charges only host memory. For a GPU model, configure the assigned
GPU budget, worker-context allowance and per-copy estimates. A model spanning
allocations must declare every allocation it actually uses. An empty estimate
map or an unknown declared key rejects loading, but the ledger cannot infer an
omitted resource: for example, a GPU model that declares only a valid host
estimate can pass and reserve zero GPU bytes. Operators must verify that the
estimates cover every affected allocation. Disabled budgets ignore estimates
for admission.

`resident_bytes` covers the loaded instance. `preparation_bytes` adds temporary
construction, parsing and warmup memory beyond residency. `execution_bytes`
covers additional native memory for the supported input sizes, batches and
concurrency. `margin_bytes` covers measurement uncertainty and allocator
variation. Resident bytes must be positive; the other amounts can be zero when
supported by measurement. Estimates are explicit and are not inferred from
artifact size, RSS or device-management queries on prediction.

Before native model construction, MLServer atomically reserves
`resident + preparation + execution + margin` for every configured replica and
every declared allocation. Main-process models have one copy. A pool with two
workers reserves two copies of every assigned model. Publication changes the
charge to `resident + execution + margin`; it does not make another reservation.
The coordinating registry's load hooks can wrap models and redirect versions,
but cannot amend already reserved memory requirements or substitute another
candidate's reservation. Wrappers retain their candidate's exact owner, including
cleanup responsibility when validation rejects the returned wrapper. A reservation
can be claimed by only one worker-pool load attempt. Reusing an active candidate
is rejected without retiring or unloading that active instance. Use a fresh
candidate for each load operation. Estimates must be supplied before loading and cover
the runtime and worker hooks' complete construction/execution envelope;
worker-local parameter changes do not retune the parent's reservation.
The registry rechecks the candidate's declared costs after runtime preparation
and before publication; a changed or missing estimate rejects that candidate
without resizing the original reservation.

During registry-managed preparation or unload, worker cleanup settles only the
pool's part. The registry keeps the complete charge until frontend unload
hooks and the returned model's cleanup also finish successfully. Direct pool
loads release their charge after confirmed pool cleanup. Terminal pool closure
can release resident native copies after confirmed worker and transport cleanup;
an already pending registry cleanup continues to retain its own charge.
Unload hooks may return wrappers, but cleanup remains bound to the original
reservation and native dispatcher. A hook cannot substitute another model's
reservation. Direct pool users must unload the owned model returned by loading;
an unbound settings-only model cannot identify an owned budgeted instance.

Replacement keeps the old generation charged while reserving the candidate's
peak. The old instance's accepted inference drains under the existing lifecycle
policy. Its charge ends only after confirmed native cleanup. A rejected
reservation leaves the previous instance available. Exhaustion raises
`ModelLoadError` (REST 422, gRPC `FAILED_PRECONDITION`) without native model
allocation or an added waiting queue. Missing or inconsistent configuration is
reported through the existing model-validation error mapping.
Readiness and initial-load diagnostics follow their existing strict or lenient
policy. Reservation occupancy does not itself change pod readiness.

Cancellation or a lifecycle deadline does not release memory while native work
continues. Failed or cancelled cleanup retains its reservation. An explicit
unload can retry supported cleanup; failed preparation disposal retains its
existing process-restart requirement. Late or duplicate completion can affect
only its original reservation, never a newer generation.

A failed worker's configured resident slots stay promised to replacement rather
than becoming capacity for another model. Recovery uses a slot only after
confirmed child exit and reserves replacement overhead together with additional
preparation memory before spawning and replaying the worker. Replay temporarily
charges the sum of its models'
preparation estimates, conservatively, even though replay is sequential. The
temporary recovery charge ends after successful replay or confirmed retirement;
successful replay retains the replacement's worker allowance. Uncertain
retirement keeps its charge owned. The worker becomes routable only after
restoration. Capacity rejection retains one pool-owned replacement obligation;
that owner retries with exponential backoff capped at a bounded delay and is
cancelled when the pool closes.
It does not create a queue of restart attempts. Remaining healthy workers keep
their existing routing while capacity is unavailable. If capacity cannot be
restored, a controlled server restart remains the operational fallback. Failed
terminal pool cleanup
continues to report its retained failure and reservations until process restart.

Calibrate against fixed artifacts, dependency versions, CPU thread settings,
providers, worker counts, supported inputs and concurrency. Measure preparation,
steady inference, replacement overlap and recovery. Keep device allocation and
native allocator retention visible in the report. Measure persistent worker and
context costs across load/unload cycles for the declared catalog envelope and
put them in `model_memory_worker_overhead`. Keep per-model estimates separate
from retained costs. Subtract main-process/library/IPC costs, inference input allowances,
response buffers, uncharged worker costs and platform headroom before setting
budgets. The input byte allowance covers admitted input,
not native execution buffers. CPU scheduling settings remain separate limits.

The runtime enforces promises made from configured estimates, not arbitrary
native allocations. It does not detect or forcibly stop an estimate overrun;
larger inputs or different concurrency require recalibration or a documented
unsupported envelope. Existing deployment memory limits and native failure/
worker recovery behavior remain in force. Software reservations do not create
hard GPU-memory isolation, and allocator-retained bytes need not return to zero
when a model reservation ends; persistent worker/allocator allowances stay
charged until worker retirement.

The configured metrics endpoint reports `mlserver_model_memory_budget_bytes`
with an `allocation` label and `mlserver_model_memory_reserved_bytes` with
`allocation` and `phase` (`preparing`, `resident`, `recovery`, `worker`) labels. These are
accounting values, not observed RSS or GPU usage. Management code can inspect
`server._model_capacity.snapshot()`; all pools in that server share this ledger.
Advanced users constructing pools directly must pass the same `ModelCapacity`
instance for pools sharing allocations.
