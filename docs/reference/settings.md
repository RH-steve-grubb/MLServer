# MLServer Settings

MLServer can be configured through a `settings.json` file on the root folder
from where MLServer is started.
Note that these are server-wide settings (e.g. gRPC or HTTP port) which are
separate from the [invidual model settings](./model-settings).
Alternatively, this configuration can also be passed through **environment
variables** prefixed with `MLSERVER_` (e.g. `MLSERVER_GRPC_PORT`).
By default, debug logging is disabled (`"debug": false`) and can be enabled with
`MLSERVER_DEBUG=1` or by setting `"debug": true` in `settings.json`.
The application log level defaults to `INFO` and can be changed with
`MLSERVER_LOG_LEVEL` (e.g. `MLSERVER_LOG_LEVEL=WARNING`).
Valid values are `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL` (case-insensitive).
Unrecognised values are normalised to `INFO` with a Python `UserWarning` at startup.
When `debug` is enabled the log level is always `DEBUG`, FastAPI debug mode is
enabled on the inference and metrics servers, and health-check endpoints are
included in access logs.
Access logging for REST and gRPC requests is enabled by default (`"access_log": true`)
and can be disabled with `MLSERVER_ACCESS_LOG=0` or by setting `"access_log": false`
in `settings.json`. Access logging is independent of `debug`. When enabled,
successful health-check GETs are filtered unless `debug` is also enabled; failed
health-check responses are always logged.

The [Inference Performance Options guide](../user-guide/performance.md) explains
how to enable worker REST JSON, compact raw FP32 gRPC inputs, REST binary
tensor data and the ZeroMQ inference transport, including their
requirements and defaults.

`model_operation_timeout` covers an accepted model lifecycle operation, including
draining inference before replacement or unload. Server shutdown gives accepted
inference across all models a separate `shutdown_drain_timeout` window, defaulting
to 60 seconds. After transports and workers stop, retained model preparation
cleanup and inference/iterator cleanup have separate waits, each bounded by
`shutdown_cleanup_timeout` (default 60 seconds). This is not a combined deadline
for both waits or for the whole shutdown. Resource shutdown errors or expiry of
either cleanup wait fail shutdown.
The cleanup timeout bounds the server's wait, not CLI or process termination:
`asyncio.run()` still cancels and joins pending tasks, so native preparation and
finalizers that defer cancellation can keep the CLI alive beyond this timeout.
See [model preparation](../engineering/model-preparation.md) and the
[inference draining policy](../engineering/api.md#draining-inference-during-model-changes-and-shutdown).

## Settings

`model_memory_budgets` enables allocation-based reservations for native model
loading, residency, replacement and worker recovery. It defaults to `{}`
(disabled). See [model memory reservations](../engineering/model-memory.md)
for measured estimates, replica accounting, failure behavior and metrics.
`model_memory_worker_overhead` supplies per-worker persistent allowances,
including process, device-context and allocator retention costs.

```{eval-rst}

.. autopydantic_settings:: mlserver.settings.Settings
```

## Inference admission limits

Set `inference_max_outstanding_per_pool` to bound accepted inference work in
each parallel pool. Models served in the main process share one limit. A slot
covers one logical request, including one streaming call, even when several
unary requests are combined into one physical batch. MLServer keeps the slot
until execution settles, including work that continues after cancellation.
Queued batch inputs remain charged until discarded or handed off to execution.
The limits also apply to model-registered REST routes. Management, recovery,
and health checks do not reserve inference capacity.

Set both `inference_input_budget_bytes` and `inference_max_input_bytes` to
bound input admitted by the REST and gRPC application. Both values must be
positive, and the per-call limit must fit within the server budget. Each call
reserves the maximum input size from the shared server budget before the
application reads a REST body, reads a gRPC stream, or decodes a unary protobuf
request. A 16 MiB budget with a 1 MiB reservation admits up to 16 such calls,
including uploads and streams awaiting their first messages. A reservation stays
charged while the handler or retained inference owns the input.

The request limit counts actual REST body bytes, including chunked bodies. If
MLServer decompresses gzip, it bounds the expanded body separately at the same
limit. For gRPC, the limit counts serialized protobuf bytes across all messages
consumed in a call. These limits bound admitted input bytes and call counts.
Allow additional memory for decoding, batching copies, native allocations,
outputs, and transport buffers. The gRPC transport may receive and buffer
a serialized message before the application sees it. Use
`grpc_max_message_length` to bound individual messages at that layer and
deployment timeouts to bound how long idle uploads or streams can occupy a
reservation.

Admission rejects immediately when capacity is exhausted. REST reports HTTP
429 for capacity exhaustion and 413 for oversized inputs. gRPC reports
`RESOURCE_EXHAUSTED` for either. Existing client deadlines and model drain
responses keep their usual semantics. All three limits are disabled by
default. Set all three to bound both accepted work and ingress. Worker
selection remains round-robin.

When at least one admission limit is enabled, the configured metrics endpoint
reports replica-wide values without model or pool labels.
`mlserver_inference_input_reserved_bytes` and
`mlserver_inference_input_before_admission` track input occupancy and remain
zero if the input byte limits are disabled. `mlserver_inference_outstanding`
tracks admitted logical requests still owned. The counters
`mlserver_inference_admitted_total` and `mlserver_inference_settled_total`
track admissions and settlements. Settled work includes confirmed
non-delivery and worker exit. A drop in client waiters does not imply a
drop in outstanding work.
