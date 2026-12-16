# Mixed-model benchmarks

Run commands from the repository root using its Poetry environment. The workload
runner and reporter are shared by the preparation comparisons and fixture families.

| Module | Purpose |
| --- | --- |
| `run` | Fixed-arrival REST/gRPC workload and raw SQLite recording |
| `report` | Per-model correctness, latency, throughput and lifecycle windows |
| `transport` | Protocol clients used by the runner |
| `fixtures.onnx` | Deterministic ONNX CPU/CUDA models and correctness scenario |
| `fixtures.classical` | Deterministic scikit-learn, XGBoost and LightGBM CPU fixtures |
| `preparation` | Fresh-server synchronous/helper/group comparisons |
| `preparation_profile` | Native construction and first/repeated execution diagnostics |

## Workload runner


The mixed-model runner supports V2 gRPC (the default) and ordinary V2 JSON
REST. It runs against one MLServer replica so repository operations and inference reach
the same catalog. Start with a disposable repository. The scenario performs
the specified model loads and unloads. Running the benchmark against an existing
server requires no ONNX installation on the client.

To check the runner before collecting a baseline, run the following from the
repository root. These checks cover output validation, missed arrivals, REST
error reporting, and client deadlines with a real worker over both protocols.
The checks run on CPU and start their own local servers. Only the large gRPC
response check loads an ONNX model. If `onnx` or `mlserver-onnx` is missing
from the Poetry environment, pytest skips that check and runs the others.

```sh
poetry run python -m pytest tests/benchmarking/check_mixed_model.py
```

To generate and serve the ONNX example locally, run these commands from the
repository root in a Poetry environment with `onnx` and `mlserver-onnx` installed.

```sh
poetry run python -m benchmarking.mixed_model.fixtures.onnx /tmp/w1-example
poetry run mlserver start /tmp/w1-example/models
```

Run the scenario in a second terminal.

```sh
poetry run python -m benchmarking.mixed_model.run \
  /tmp/w1-example/scenario.json /tmp/w1-run.sqlite --local-resources
```

For REST, run the same scenario against a fresh server with a separate database.

```sh
poetry run python -m benchmarking.mixed_model.run \
  /tmp/w1-example/scenario.json /tmp/w1-rest.sqlite --protocol rest --local-resources
```

The default addresses are `localhost:8081` for gRPC and `http://localhost:8080`
for REST. Override them with `--address`. The recorded deployment identifies
the protocol. For a comparison keep both models, payloads, offered rate,
worker count, and allocation fixed across runs.

The gRPC client accepts serialized responses up to 4 MiB by default. For a
model with larger outputs, add `--grpc-max-receive-message-bytes 67108864`
to the runner command to allow up to 64 MiB per response, including protobuf
overhead. The option accepts 1 through 2147483647 bytes. The report records
the effective limit in `deployment.grpc_max_receive_message_bytes`. MLServer's
`grpc_max_message_length` sets the server's send and receive limits separately
from the client. A reply must fit both the server's send limit and the client's
receive limit. The client option applies only to gRPC.

The example warms model A, loads B while A serves, then interleaves version 1
of A and B. Their fixed ONNX weights produce different expected values for the
same input. For the qualified CUDA device-zero profile, generate the example
with `--cuda` in an environment with the locked CUDA dependencies and a visible
GPU. Record the allocation, device identity, driver, server settings, source
revision and lockfile with the results.

The scenario specifies the model names, versions, artifact hashes, V2 inputs and
expected output tensors. Each target has a traffic weight and an optional start
time. The runner checks the response ID, model, version, output names, shapes,
types and values. It uses exact comparison for integer tensors and configurable
absolute and relative tolerances for floating point. Use JSON strings for
UTF-8 `BYTES` tensors on either protocol. When using an existing
deployment, supply the hashes of the artifacts actually deployed. The client
cannot discover them from inference responses.

Set the offered rate (model invocations/second), warmup and measurement durations
(seconds), seed, deadline and maximum concurrent client calls. Management
actions use measurement-relative timestamps and have a separate timeout. Each
action records the expected and observed status (`OK`, a gRPC code name,
or for REST failures a detail such as `HTTP_404`). Use a new database and
the same starting catalog for each comparison. If the runner raises an
exception, the database retains completed observations for diagnosis. The
report marks the run `incomplete`, omits throughput estimates (JSON `null`),
and exits nonzero. A `complete` run finished collection. Its per-model outcomes
show whether the replies were correct. Older databases have no completion
marker. The reporter labels them `unrecorded` when the expected number of
measured arrivals is present and `incomplete` when measured arrivals are missing.

- **Offered and completed traffic.** Every scheduled arrival has a database row,
  including arrivals missed because the client was late or at its concurrency
  limit. Scheduling uses the client's monotonic clock. Slow responses do not
  reduce the offered rate. Measurement starts after the warmup interval ends
  and all warmup requests finish. A request due exactly at the end of a phase
  falls outside that phase. Response latency runs from submission to receipt
  or request error. Windowed throughput counts
  correct responses received within the window, including responses to earlier
  arrivals. Outcomes and latency are grouped by intended arrival time, including
  requests whose responses came back after the window.
- **Client and worker outcomes.** The acceptance lower bound counts replies
  matching the request ID, model, version, and expected tensor structure, even
  when their values differ. Malformed or mismatched replies are recorded as
  `wrong_output` and excluded from the bound. A raw gRPC reply must have one
  buffer per output, including an empty buffer for a zero-element output, and
  omit typed contents. For older databases the bound counts only correct replies,
  since they did not record this distinction. A deadline alone cannot tell
  the client whether execution started or finished. When gRPC reports that
  the client received an oversized message, the outcome is `client_receive_limit`.
  Other `RESOURCE_EXHAUSTED` errors count as `rejected`. Inspect `attempt.detail`
  in SQLite for the gRPC status and diagnostic, including the sizes gRPC reports.
  For REST, HTTP 429 counts as rejected, a client timeout as a
  deadline, and other HTTP failures retain their status (for example, `HTTP_503`).
  Other gRPC failures retain their status code. The existing
  `parallel_request_queue` histogram samples registered response waiters,
  including management messages. It cannot measure execution occupancy.
- **Interference and memory.** The summary includes per-model before, during
  and after windows around each measured management operation. These are
  client-observed management intervals. Registry and pool debug logs identify
  preparation, publication, pending/completed cleanup and recovery separately.
  Use `--local-resources` only when the client shares the server's container or
  cgroup. Samples identify the cgroup memory file and each visible GPU UUID.
  GPU memory is device-wide. Each sample is timed outside the prediction path.
  An unavailable memory reading produces a warning. Traffic and sampling of
  the other resources continue.
- **Optional execution trace.** For ordinary unary gRPC and default JSON REST inference
  with parallel workers, set the following in server `settings.json` and capture server
  stdout using either the default text formatter or MLServer structured JSON logging.

  ```json
  {"logging_settings": {"version": 1, "disable_existing_loggers": false,
    "loggers": {"mlserver.parallel.execution": {"level": "DEBUG", "propagate": true}}}}
  ```

  After worker activity settles, use the following command. It associates the
  runner's unique request IDs with internal worker message IDs. Started,
  returned and raised events describe the worker's model call. A worker exit
  can leave a start without a terminal observation. Client and worker clocks
  are independent. The report also computes mean model-call duration from
  paired timestamps within the same worker. Repeat with tracing disabled and
  enabled using the same artifacts, mix, seed, deadlines, and resource settings
  to measure its cost.

  ```sh
  poetry run python -m benchmarking.mixed_model.report /tmp/w1-run.sqlite \
    --worker-log /tmp/mlserver.log
  ```

Keep the database for comparisons. Its `run`, `attempt`, `lifecycle` and
`resource` tables hold the scenario, per-attempt timings, management timeline
and memory samples. A row in `completed_run` records that collection finished.
A correct response from a different model or version fails
the output check. Wrong outputs, unexpected lifecycle results and targets without
any correct measured reply make the runner exit nonzero. Inspect RPC errors,
deadlines and missed arrivals separately. The example load and latency measurements do not set deployment capacity targets.

## Preparation comparisons

Runtime configuration and lifecycle behavior are documented in
[model preparation](../../docs/engineering/model-preparation.md).


From a checkout with the locked dependencies installed through Poetry:

```sh
# CPU-only comparison, three repeats of each configuration and protocol.
poetry run python -m benchmarking.mixed_model.preparation /tmp/onnx-preparation-cpu --providers cpu

# CPU and CUDA comparisons on an allocated GPU, using the CUDA dependency groups.
# Set LD_LIBRARY_PATH before starting Python as described in the CUDA test guide.
poetry run python -m benchmarking.mixed_model.preparation /tmp/onnx-preparation-comparison

# Recompute results from retained SQLite databases.
poetry run python -m benchmarking.mixed_model.preparation /tmp/onnx-preparation-comparison --report-only

# Generate a classical-runtime fixture once, then reuse its exact artifacts.
poetry run python -m benchmarking.mixed_model.fixtures.classical /tmp/xgb-fixture \
  --runtimes xgboost xgboost
poetry run python -m benchmarking.mixed_model.preparation /tmp/xgb-preparation \
  --fixture /tmp/xgb-fixture --providers cpu
```

Run CUDA comparisons in a GPU-enabled environment with the checkout's locked
CUDA dependencies installed through Poetry. When staging a checkout into a
container, include uncommitted changes and verify that the imported MLServer
source is that checkout. Record source hashes, image digest, dependency lockfile
and resource allocation with each comparison.

Each trial retains settings, scenario, artifacts, server/client logs and SQLite.
The generated fixtures use two models and a fixed-rate workload:
60 arrivals/s, seed 17, one-second warmup, six-second measurement, eight client
slots and a two-second deadline. A loads first; B loads at one second and joins
traffic at three seconds. Configurations are synchronous shared worker, threaded
shared worker and separate named groups, including the idle default worker.
Serving comparisons use the default Queue inference transport. The preparation
regressions additionally exercise blocked native loads and replacement-worker
replay with Queue and ZeroMQ for every runtime. Classical fixtures use deterministic
tree ensembles, with a small A and larger B. The runner caps OpenMP/BLAS threads
at one for these fixtures and records those environment settings; custom fixtures
must be CPU fixtures. `--modes shared thread groups` can select comparison modes.
Alternate repeats reverse configuration order. Server startup uses real REST
liveness; each trial uses a fresh server. Reports retain per-model correctness,
latency, throughput and before/during/after load windows. Misses, deadlines and
bounded rejections remain visible; the report imposes no throughput threshold.
It rejects unverified targets, wrong outputs, unexpected errors and unexpected
lifecycle outcomes. Resource samples cover the client/server cgroup and
device-wide GPU memory, including other allocations inside that scope; they
are not model-only memory. `resources.json` additionally
records cgroup CPU counter deltas and wall-clock elapsed time around the client
subprocess, plus server and child process PSS after the workload. These CPU
counters include the driver
and client; PSS is a sample, not a peak or per-model memory estimate.

To inspect preparation components separately, profile a generated trial:

```sh
poetry run python -m benchmarking.mixed_model.preparation_profile \
  /tmp/onnx-preparation-comparison/cpu-rest-0-thread
```

This diagnostic supports ONNX and classical fixtures. It runs the unchanged
preparation body synchronously in an isolated process. It records artifact reads,
protobuf parsing/serialization, native session construction/allocation,
metadata extraction, any configured graph-buffer setup,
and a separately checked first execution followed by repeated executions. The
loader does not add automatic warmup; the first execution is a diagnostic probe.
Stages overlap (metadata extraction includes another read/parse), and profiler
overhead is included. Do not sum nested timings or combine these measurements
with the serving comparison. Effective providers and known outputs are checked.
For classical runtimes, it reports Python-visible file-read self time and native
loader/constructor timings from cProfile. Native parsing and allocation remain
combined where the library exposes no separate calls. First and subsequent
executions are checked separately and include asyncio runner overhead. No parsing
optimization or automatic load-time warmup is introduced by these changes.

## Results and artifacts

Each comparison trial retains generated model artifacts/settings, `scenario.json`,
server/client logs, `run.sqlite` and `resources.json`; report regeneration writes
`results.json`. Historical measurements and W4 handoff records are kept separately
under `~/Documents/mlserver_multi_model`, rather than committed to the repository.
