# Streaming

Out of the box, MLServer includes support for streaming data to your models. Streaming support is available for both the REST and gRPC servers.


## REST Server

Streaming support for the REST server is limited only to server streaming. This means that the client sends a single request to the server, and the server responds with a stream of data.

The streaming endpoints are available for both the `infer` and `generate` methods through the following endpoints:

- `/v2/models/{model_name}/versions/{model_version}/infer_stream`
- `/v2/models/{model_name}/infer_stream`
- `/v2/models/{model_name}/versions/{model_version}/generate_stream`
- `/v2/models/{model_name}/generate_stream`

Note that for REST, the `generate` and `generate_stream` endpoints are aliases for the `infer` and `infer_stream` endpoints, respectively. Those names are used to better reflect the nature of the operation for Large Language Models (LLMs).


## gRPC Server

Streaming support for the gRPC server is available for both client and server streaming. This means that the client sends a stream of data to the server, and the server responds with a stream of data. 

The two streams operate independently, so the client and the server can read and write data however they want (e.g., the server could either wait to receive all the client messages before sending a response or it can send a response after each message). Note that bi-directional streaming covers all the possible combinations of client and server streaming: unary-stream, stream-unary, and stream-stream. The unary-unary case can be covered as well by the bi-directional streaming, but `mlserver` already has the `predict` method dedicated to this use case. The logic for how the requests are received, and processed, and the responses are sent back should be built into the runtime logic.

The stub method for streaming to be used by the client is `ModelStreamInfer`.


## Limitation

Streaming has the following requirements.

- Run models that use a custom `predict_stream` implementation in the main
  server process. Set model-level `parallel_workers` to `0` to opt that model
  out, or set server-level `parallel_workers` to `0` to disable parallel
  inference for all models. For a parallel model, the built-in streaming
  fallback passes the first input to a worker's `predict` method and yields
  one response.
- for REST, the `gzip_enabled` setting should be set to `false` to disable GZIP compression, as streaming is not compatible with GZIP compression (see issue [here]( https://github.com/encode/starlette/issues/20#issuecomment-704106436))

MLServer advances and closes each custom stream in the same asyncio task.
When a client disconnects, cancellation reaches the generator and the model
stays loaded through explicit iterator close. A generator can also enter its
`finally` block during normal iteration, before cancellation. Declare awaited
finalizers with `mlserver.inference_lifetime.inference_cleanup()` to protect
that cleanup in the iterator's own task:

```python
from mlserver.inference_lifetime import inference_cleanup

async def responses():
    try:
        async for response in generate():
            yield response
    finally:
        with inference_cleanup():
            await release_model_resources()
```

Keep generation and yields outside that scope. Unmarked code awaited during
iteration remains cancellable, including an unmarked `finally` block.
For work that continues after
coroutine cancellation, such as a prediction or cleanup offloaded with
`asyncio.to_thread`, custom streams can use
`mlserver.inference_lifetime.finish_inference(awaitable)` to retain the model
until that work settles. The built-in streaming fallback uses the same
cancellation and execution ownership as `predict`. Worker-backed predictions
remain tracked by the dispatcher until execution settles.

Async iterators returned by model-registered custom REST endpoints in a
`StreamingResponse` follow the same cleanup ownership rule. Cancelling the HTTP
request or disconnecting cancels cooperative generation; model unload or
replacement still waits for declared iterator cleanup. Synchronous response iterators keep
Starlette's shielded thread behavior. Disconnect monitoring begins once the request
body has been consumed, preserving lazy request-body reads. Detached native work
inside an async iterator
still needs `finish_inference` when it can outlive coroutine cancellation.

After the shutdown inference drain window expires, MLServer stops response
production and the workers, then joins retained preparation cleanup followed by
inference and iterator cleanup. Each wait gets up to `shutdown_cleanup_timeout`
seconds (default 60); this is not a combined shutdown deadline. The CLI keeps its
event loop alive during these waits. Resource shutdown errors or expiry of either
wait fail shutdown. This setting bounds the server's cleanup wait, not CLI or
process termination. On exit, `asyncio.run()` still cancels and joins pending
tasks; native preparation or a finalizer that defers cancellation can keep the
CLI alive beyond the timeout.
