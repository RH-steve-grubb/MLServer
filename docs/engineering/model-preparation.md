# Model preparation

Loading an artifact can delay predictions for other models in a shared worker.
Scikit-learn/joblib deserializes an estimator; XGBoost reads its artifact and
constructs its sklearn wrapper and native booster; LightGBM constructs its native
booster from a file. ONNX reads and parses its graph, creates a native session and
any configured CUDA Graph buffers, and extracts metadata. The default remains
synchronous preparation for all four runtimes.

[Model memory reservations](model-memory.md) can separately bound the memory
promised to preparation, residency, replacement and worker recovery. The helper's
one-job bound controls preparation concurrency; it is not a memory budget.

To opt into bounded preparation in a dedicated thread, put this in the model's
`model-settings.json`:

```json
{
  "name": "example",
  "implementation": "mlserver_onnx.OnnxModel",
  "parameters": {
    "uri": "model.onnx",
    "preparation_thread": true
  }
}
```

`parameters.preparation_thread` is a model-level setting supported by all four
built-in runtimes.
`MLSERVER_MODEL_PREPARATION_THREAD=true` supplies its environment default; an
explicit model parameter overrides it. Custom runtimes can adopt
`mlserver.preparation.prepare_model` with their own result and disposal;
the parameter alone does not change a custom runtime's loading behavior.
Its synchronous disposal callback must release the supplied result's resources
on success. The helper does not assume that retrying a partially failed callback
is safe.

The helper allows **one running preparation per process, with no waiting
queue**, shared across the built-in runtimes. Another helper submission fails
with `ModelLoadError` describing exhausted preparation capacity (REST 422,
gRPC `FAILED_PRECONDITION`, using the
existing model-load error mapping). Existing lifecycle coordination still
serializes worker-pool changes. Replacement workers replay committed models,
then staged reloads, sequentially before becoming ready, respecting the same
helper bound.
In-process startup without parallel workers can submit different model loads
concurrently; opting all of them into the helper does not create an automatic
startup queue. Callers must serialize such loads or handle the bounded rejection.
The global default of one inference worker remains unchanged.

The executor is created when the load runs, after worker startup. It is dedicated
to that preparation and shut down when its native work settles. Predictions keep
their existing execution path; the helper does not offload predictions or make
shared prediction buffers concurrently accessible. Python/GIL work and CPU,
memory and GPU contention can still delay inference.

Each runtime returns a complete preparation result before changing candidate
fields. The classical runtimes transfer the native estimator/booster from a
disposable holder. ONNX returns its session, run options, CUDA wait receipt,
input/output names and metadata together. Effective provider and session options
remain attached to that session. The registry owns publication and request
draining. A timeout does not publish a late candidate: the existing registry
keeps the exact load and its cleanup, and a same-name retry
waits for that cleanup. If the helper waiter itself is cancelled, it waits for
native completion and disposes of the result before releasing preparation
capacity. Completed result holders release their native references after transfer
or successful disposal.

If disposal raises after cancellation or load invalidation, the process retains
the exact result, callback, cleanup error and initiating interruption before
clearing diagnostic frames. The original interruption still propagates with
`cleanup_error` and `preparation_cleanup` attributes; the latter identifies the
retained owner. Registry cleanup also associates owners created by nested runtime
preparation tasks and load hooks with the exact candidate, so their reservation
remains charged even when a hook fails or translates/handles a child interruption.
Repeated hooks merge the same owner by identity, and rejected hook wrappers do
not inherit the candidate's disposal owners.
The registry also checks those owners after preparation reports success; a
runtime cannot hide an unresolved child disposal by catching its interruption
and returning `True`.
Helper capacity is not returned. Further preparation and shutdown
report `ModelLoadError` with the retained cleanup failure. This is an explicitly
unrecoverable process state requiring a process restart; callbacks are not
automatically retried, and repeated cancellation or shutdown cannot erase the
owner or affect another result. The built-in reference-dropping callbacks retain
their existing behavior.

On preparation failure, finished traceback-frame locals are cleared
so retained diagnostics do not retain partial native values; exception types,
messages, causes and traceback locations remain available. Runtime unload drops
that instance's native references after its accepted work drains. A library must
still release its own internal native allocations on constructor failure.

A thread cannot interrupt an uncooperative native call. Server shutdown joins
retained load cleanup within `shutdown_cleanup_timeout`; expiry reports failure
and keeps the cleanup owner. Retained inference cleanup has its own wait using
the same timeout; the setting is not a combined shutdown deadline.
This bounds server waiting, not thread termination
or interpreter exit. Worker-process termination follows the worker lifecycle rules.

When shutdown begins, new model loads and replacements receive HTTP 503 or gRPC
`UNAVAILABLE`, including while inference is still draining. Accepted load
operations are interrupted, with native preparation retained for cleanup.
Publication guards remain invalid even if the server is subsequently restarted,
so a late callback cannot publish an abandoned candidate. Unload and cleanup
remain available to release existing resources.

If shutdown interrupts startup loading, `start()` returns cleanly after successful
shutdown when every exception-group leaf is an interruption, including nested
groups from load hooks. Mixed groups containing a genuine startup failure still
propagate. Explicit caller cancellation remains cancellation, and shutdown cleanup
errors still fail startup.
The check includes `BaseExceptionGroup` cancellation leaves and the outcomes of
all startup model loads, so one model's interruption cannot hide another model's
genuine failure. A runtime cleanup task ending in cancellation or a nonfatal
group containing cancellation is reported as an unload failure, with the full
original error retained as its cause. This allows the separate inference-cleanup
wait to run. Cancelling the cleanup waiter itself leaves its cleanup owners
running; ordinary exception groups and fatal leaves preserve their original
propagation behavior.

An in-process load hook must not directly await `server.stop()` from the
registry's active load task. This raises `RuntimeError` before shutdown state
changes: shutdown cannot wait for a load that is itself waiting for shutdown.
To request shutdown, schedule `asyncio.create_task(server.stop())` and return from
the hook without awaiting that task. Shutdown can then supervise the load and any
candidate cleanup, including a subsequent cleanup failure.

Separate named inference pools remain the alternative when stronger separation
of loading and serving is needed. Set different `parameters.inference_pool_gid`
values for the models. They consume additional processes and runtime/device
memory. Select between these configurations using measured inference latency
during loading, time to readiness, and available resources.

Preparation preserves each runtime's existing loading and prediction strategies.
ONNX path-to-bytes construction, metadata parsing, external tensors, provider
selection, thread options, graph buffers and CUDA synchronization keep their
existing semantics. The classical runtimes keep their existing artifact formats
and loader defaults. Select the helper using evidence for the actual runtime,
artifact and allocation: fixture measurements do not qualify arbitrary estimators,
custom deserializers or library versions for construction on another thread.

## Benchmarking

See [mixed-model benchmarking](../../benchmarking/mixed_model/README.md#preparation-comparisons)
for fixture generation, synchronous/helper/group comparisons, component profiling,
recorded metrics and reproduction commands.
