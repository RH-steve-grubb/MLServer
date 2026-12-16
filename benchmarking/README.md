# Benchmarking

These tools benchmark MLServer over gRPC and REST. The k6 examples use the
local test server. The mixed-model runner can also target a deployed replica.

See [mixed-model benchmarks](mixed_model/README.md) for the Python runner,
preparation comparisons, fixture generation and component profiling.

## Previously recorded single-model inference results

|      | Requests/sec | Average (ms) | Slowest (ms) | Fastest (ms) |
| ---- | ------------ | ------------ | ------------ | ------------ |
| gRPC | 2259         | 128.46       | 703.84       | 3.09         |
| REST | 1300         | 226.93       | 304.98       | 2.06         |

## Setup

The single-model inference and fixed 20-model benchmarks use k6.
The mixed-model benchmark uses Python through the repository's Poetry environment.
All three scenarios support REST and gRPC. [Install k6](https://k6.io/docs/getting-started/installation/)

## Data

You can find pre-generated requests under the [`/data`](./data) folder.

### Generate

You can re-generate the test requests by using the
[`generator.py`](./generator.py) script:

```shell
python generator.py
```

## Usage

Run the k6 commands from `benchmarking/`. For the 20-model scenario, run
`./clone-models.sh` before starting the server. Start the k6 test server with

```shell
make start-testserver
```

### Inference benchmark

You can kickstart the HTTP and gRPC inference benchmark by running either:

```shell
make benchmark-rest
make benchmark-grpc
```

These will first load a **Scikit-Learn model trained on the Iris dataset**, and
perform an inference benchmark leveraging both the HTTP and gRPC interfaces
(lasting 60s each).
The model has been set up so as to leverage adaptive batching (i.e. grouping
several requests together on the fly).

At the end of the benchmark, the benchmark scenarios will unload the used model
from the MLServer instance.

### Multi-model k6 scenario

From `benchmarking/`, run `./clone-models.sh` before starting the test server.
It creates ten Iris and ten sum-model copies in the benchmark repository.
Run `make benchmark-mms-rest` or `make benchmark-mms-grpc` against a fresh
server for each protocol. Each scenario loads and invokes all twenty copies
and leaves them loaded. A passing run completes all twenty load/inference pairs
and passes all forty status checks. A missing iteration fails the run.
Both protocols use the same model sequence and their corresponding V2 fixtures.
