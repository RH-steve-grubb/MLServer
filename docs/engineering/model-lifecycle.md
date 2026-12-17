# Model lifecycle: theory of operation

This document describes model management within one MLServer process and its
workers. It is the reference for lifecycle changes and for future instrumentation.
The state names below describe the implementation; they are not new public API
values. Committed state is held in memory, not a durable transaction log.

For the optional bounded preparation helper, its runtime integrations and its
interaction with these ownership rules, see [model preparation](model-preparation.md).

## Owners and identities

| Component | Responsibility |
| --- | --- |
| `MultiModelRegistry` | Resolves a public model name to its `SingleModelRegistry`. |
| `SingleModelRegistry` | Serializes changes for that name; owns frontend instances, version/default selection, pending replacements, preparation and cleanup. |
| `InferencePoolRegistry` | Resolves the default, named or environment pool; serializes mutations sharing that pool key; retains initialization, extraction and failed-close owners. |
| `InferencePool` | Owns processes and their parent resources; tracks committed replay settings, staged preparation, uncertain updates and recovery. |
| `Dispatcher` and parent transport | Select routable workers, retain accepted executions independently of response waiters, own socket operations, and revoke stopped worker instances. |
| Worker `MultiModelRegistry` | Holds the actual runtime instances for that process and acknowledges model updates. |

A public `(name, version)` identifies a lookup, not a unique lifetime. Replacement
instances can have exactly the same name/version. A worker PID likewise identifies
an OS process number, not an incarnation forever. Resource cleanup follows the
actual instance. Worker update messages have distinct UUIDs, so an old response
cannot complete a newer update. Inference admission associates each accepted
request with its exact model instance before batching or dispatch can suspend.
Dispatched work also records its message identity and selected worker incarnation.

## State has several independent dimensions

| Dimension | Meaning |
| --- | --- |
| Registered | A frontend lookup can find the instance. A fresh loading entry can be registered before it is ready. |
| Prepared | Runtime loading and load hooks have succeeded for the candidate. A replacement can be prepared without being committed. |
| Committed | This instance/configuration is the selected generation. Replacement publication occurs before releasing the displaced instance. |
| Ready | Runtime readiness takes effect after registry preparation completes. Public readiness also requires open inference admission and, for a parallel model, a routable worker and, with ZeroMQ, a working response receiver. |
| Routable worker | The dispatcher may select this worker. Quarantine removes eligibility even when committed frontend settings remain intact. |
| Retired | The instance has lost serving eligibility; it may still own resources or unfinished cleanup. |
| Released | Cleanup has completed, or native process exit and parent-resource retirement have been confirmed. Removing a dictionary entry is insufficient evidence. |

For example, a published replacement retains its loaded state while its pool is
quarantined after an unacknowledged cleanup update. Its model readiness probe
returns false. Its repository index row, when included, reports `UNAVAILABLE`
until the pool can serve again. An abandoned candidate can be absent from
lookups while its native preparation remains owned. Observability must preserve
these distinctions.

The frontend flow is shown in plain text so it can be read alongside source and
test output. These are descriptive transitions enforced by the existing locks,
owned tasks and identity checks; there is no central state-machine engine.

```text
                         load requested
                               |
                               v
                       waiting for locks ---- caller cancels ---> no mutation
                               |
                         mutation accepted
                               |
                               v
                    close requested target admissions
                               |
                               v
                    wait for accepted inference ---- drain expires ---> keep busy instance
                               |
                         drain confirmed
                               |
                               v
                      preparing candidate
                        /             \
             failure / deadline        preparation succeeds
                     |                         |
                     v                         v
              retire candidate          drain redirected target
                     |                  (if discovered during load)
                     |                         |
                     |                         v
                     |                  publish candidate [COMMIT]
                     |                         |
                     v                         v
               owned cleanup           cleanup displaced instance
                /        \                /               \
           confirmed    failed        confirmed           failed
               |           |              |                 |
               v           v              v                 v
            released    retained       old instance    retained old owner
                        owner/error      released       and cleanup error
                           |                               |
                  explicit cleanup retry         candidate stays committed
```

This diagram omits the parallel pool's separate recovery state. A model mutation
can leave the caller while a retained owner continues preparing, reconciling or
cleaning. A failed pool close has a recorded terminal result, rather than the
local model cleanup retry shown above.

During replacement preparation the requested old frontend instance stays selected
with inference admissions closed. A fresh candidate may have a not-ready loading
entry. Candidate cleanup waits for its owned preparation to settle; a deadline does
not skip that dependency.
Explicit unload or a later replacement retires a committed instance through the
same owned-cleanup path. Worker routing eligibility is a separate dimension.

## Load, replacement and unload

A load waits for the name's lifecycle lock. Pool-backed hooks additionally resolve
the pool key and serialize mutations sharing that pool. Cancellation before lock
acceptance changes no model. After acceptance the existing deferred-cancellation
policy returns the operation's result/error despite caller cancellation, subject
to its configured cooperative deadline. This deadline includes inference draining
before replacement or unload. If draining expires, the busy instance stays loaded
and admissions reopen only where its state is confirmed safe.

For a fresh load, the frontend can register a not-ready loading entry, runs hooks
in order, and awaits the exact runtime preparation task. A hook can transfer
ownership to a wrapper. Pool preparation requires acknowledgements from workers;
its frontend hook remains staged until subsequent hooks/preparation succeed.
Successful preparation marks the model ready and makes committed settings
eligible for later replay.

For a replacement, inference accepted against the requested target drains before
the candidate prepares. A load hook or the runtime's `load()` can change the
candidate's version and displace another registered instance. That target drains
when the redirection is discovered, possibly after runtime preparation, and always
before publication. At publication the prepared replacement becomes selected
before old-model cleanup. Worker preparation and worker publication are distinct:
prepared worker replacements remain staged until the frontend sends the
old-generation unload.
New inference becomes eligible after the pool confirms the worker switch, including
when the lifecycle caller has already reached its deadline.
Precommit failure discards only the candidate and preserves the previous committed
identity/settings. Postcommit cleanup failure preserves the new committed state;
it can still make the operation report an error and can quarantine the pool.
An operation error alone therefore does not establish which generation is active.

Explicit unload first closes admissions and drains accepted inference. It then
removes serving eligibility and gives the selected exact instance a retained
cleanup owner before awaiting resource release. Versionless inference and
`unload_version(..., version=None)` select the default version. Whole-name unload
drains all selected versions. Worker messages
target an exact version, including an unversioned instance; absence cannot select
and delete a healthy sibling version.

## Accepted inference and shutdown

The admission check and registration of model use share one synchronous gate.
Versionless requests retain the instance selected at admission. Batches transfer
their logical request owners to the physical prediction task. Worker dispatch
registers the selected worker and message identity before sending can suspend.
A response, confirmed non-delivery, or confirmed worker exit settles that execution
once. Cancelling a response waiter leaves possibly delivered work owned until its
actual outcome. Accepted inference is never replayed on a replacement.

Supported REST, gRPC, optimized worker paths, and model-registered custom routes
use these rules. In-process cooperative predictions receive cancellation. A stream
advances and closes in one task, retaining its model through explicit close.
Awaited async-generator finalizers must use `inference_cleanup()` to protect
cleanup reached during normal iteration from cancellation. Generation remains
cancellable; MLServer cannot identify an unmarked generator's `finally` phase.
This also applies to async iterators returned in a custom REST
`StreamingResponse`: response cancellation reaches cooperative generation once,
while declared iterator cleanup stays owned after the HTTP waiter ends. Starlette
thread-backed response iterators retain their shielded thread behavior.
Framework threads remain owned until they return. A runtime can retain detached
native work with `finish_inference` while handling managed inference.

Server shutdown closes admissions across the replica and requests cancellation of
startup loads. Accepted inference shares one `shutdown_drain_timeout` window,
defaulting to 60 seconds. At expiry, admitted REST response waiters are cancelled
and transport shutdown proceeds while unfinished execution remains owned.
The server stops gRPC and REST, joins accepted startup loads, closes inference
pools, then stops metrics. It joins retained preparation cleanup, followed by
retained inference and iterator cleanup. Each join has its own
`shutdown_cleanup_timeout` window (default 60 seconds); this is not a combined
shutdown deadline. Resource shutdown errors or expiry of either cleanup window
fail shutdown instead of reporting success. The cleanup timeout bounds the
server's wait, not CLI or process termination. On exit, `asyncio.run()` still
cancels and joins pending tasks; native preparation and finalizers that defer
cancellation can keep the CLI alive beyond the timeout.
Startup loads that defer cancellation remain owned
until they settle. The active `start()` call also joins the shutdown invocation
before returning, so the CLI event loop cannot cancel pool close after the
transports finish. This joins the invocation completion, not the entire task of a
direct `stop()` caller. The inference drain deadline is independent of the model
lifecycle deadline. See the [API policy](api.md#draining-inference-during-model-changes-and-shutdown).

## Worker updates, recovery and retirement

Pool replay inventory records desired committed configuration, not every load
ever dispatched. A frontend deadline cannot retract an update already delivered
to a worker. The pool retains its waiter, quarantines the affected pool, and
settles the update before acknowledged rollback/cleanup restores routing.
Independent pools remain available. Other models sharing an uncertain pool lose
routing availability while their committed settings are retained.

A worker restart waits for staged publication and recovery before replay. It owns
the worker before native acquisition, replays the committed state, and publishes
readiness only after successful initialization. Abandoned candidates cannot enter
replay merely because a worker restarts. A stopped worker is revoked from routing
and transport sends, including sends queued from a foreign event loop. Confirmed
process exit and successful parent queue/feeder retirement are separate events.
Worker selection, readiness publication, and routing withdrawal share the same
bookkeeping lock. Shutdown or recovery therefore cannot remove a routing entry
between a foreign caller selecting its PID and obtaining its Worker instance.

Worker-stop and replay rollback transfer retirement ownership before transport
revocation. A socket-close error still permits response failure notification,
independent worker cleanup and the existing bounded replacement obligation.
Unreleased sockets remain owned by the transport, independently of child exit and
queue retirement. Replay keeps its initiating error and exposes a secondary
`cleanup_error`; failed cleanup stays observable and unfinished resources stay
owned. Temporary capacity rejection retains one cancellable replacement owner
with capped backoff; permanent replay or acquisition failures remain terminal
for that attempt.

Automatic replacement includes queue allocation and process start in that same
rollback boundary. An acquisition failure retires only the candidate acquired by
that accepted attempt; it does not wait for the whole pool to close. A candidate
without a PID can still own parent queues. Failed rollback retains the candidate
and cleanup error, while healthy siblings continue serving committed state. Close
can take over the retained cleanup through its existing bounded shutdown path.

That receiving close inventory also accepts never-started candidates. A missing
PID requires queue/feeder retirement without process stop, kill, join or an exit
status. The owner remains if release fails. Worker-stop hooks apply to started
workers; a partially acquired candidate does not become one through cleanup.

Shutdown requests closure before waiting for lifecycle locks. Each manager retains
one close operation; repeated callers join it and observe its result/error.
Cancellation of a close waiter does not cancel cleanup. Existing deadlines and
bounded stop/kill/join mechanisms bound escalation; unfinished resources and errors
remain owned. Endpoint directories and owned environments outlive the resources
using them. Borrowed environments are never deleted.

## Basis for future observability

Instrumentation should record transitions and their owners, rather than infer
release or rollback from a caller's outcome. The following are semantic event/span
boundaries for future instrumentation; these proposed signals are not implemented
by the lifecycle repairs described here.

| Boundary | Observation that matters |
| --- | --- |
| Requested / accepted | Separate time waiting for name/pool locks from time spent performing an accepted mutation. |
| Preparation started / settled | Record the actual instance and outcome, including settlement after caller deadline. |
| Replacement published | Identify the selected replacement and displaced instance independently of cleanup outcome. |
| Caller deadline / cancellation | Distinguish pre-acceptance cancellation, deferred cancellation and deadline expiry; none proves native interruption. |
| Worker update delivered / acknowledged | Correlate each message UUID and worker incarnation; retain late settlement as a separate observation. |
| Quarantine entered / recovery finished | Measure affected pool/model availability and the duration of uncertainty; failed recovery must not emit a routing-restored event. |
| Cleanup started / failed / confirmed | Separate retirement from actual resource release and preserve primary and secondary errors. |
| Worker exit / queues retired | Record confirmed status and separate parent-resource completion. A termination request is not an exit observation. |
| Close requested / completed / failed | Report the retained close result; a cancelled waiter is not a successful manager close. |

Logs/traces can correlate public model identity, an instance/operation correlation
identifier, pool key, worker incarnation/PID, message UUID and transport. Correlation
identifiers can correlate the admission's exact model instance with the dispatched
message and worker incarnation. Avoid unbounded IDs as metric
labels. Phase, outcome and transport can support bounded counters/histograms;
per-model or pool labels need an explicit cardinality policy. Gauges for registered/loading models,
routable workers, quarantined pools and retained cleanup owners represent different
quantities and must not be combined into a single "loaded" count.

Measure preparation, publication-to-cleanup completion, reconciliation and close
separately. A request-duration metric ending at timeout cannot measure the lifetime
of native work that continues afterward. A successful replacement followed by old
cleanup failure is a committed replacement plus a cleanup failure, rather than a
failed publication.

## Limits and verification

Cooperative asyncio deadlines cannot interrupt a blocked event loop or establish
that native/thread/process work has stopped. Unsettled local native preparation
can retain a model name indefinitely; unconfirmed native or reader cleanup remains
an observable terminal failure. Arbitrary detached extension work is unsupported
unless its author supplies independent ownership and timeout boundaries.

These lifecycle mechanisms protect publication, rollback identity, replay
eligibility, quarantine, and cleanup. Accepted inference retains its selected
instance through queued and dispatched execution and model-dependent cleanup.
Extensions that detach native work must expose that lifetime through
`finish_inference`. Work limits and payload-memory bounds remain separate capacity
controls. The current replacement policy drains the old generation before changing
its executable state.

The detailed ownership and failure contracts below qualify these flows.

### Regression test guide

The test context blocks describe each scenario, expected result and controlled
ordering. The main starting points are:

| Boundary | Tests |
| --- | --- |
| Accepted inference, cancellation, transport settlement, custom routes and shutdown drain | `tests/test_inference_drain.py` and `tests/test_lifecycle_ownership.py` |
| Custom async response cleanup, disconnects, and lazy request bodies | `tests/test_custom_stream_lifetime.py` |
| Signal shutdown ownership and CLI child/semaphore completion | `tests/test_server.py` and `tests/cli/test_start.py` |
| Queue exit before/after waiter registration and terminal error preservation | `tests/parallel/test_zmq_queued_send.py` |
| Local preparation, wrapper substitution, publication and failed cleanup | `tests/test_lifecycle_ownership.py` |
| Partial worker acknowledgement, late settlement and exact-version rollback | `tests/parallel/test_lifecycle_recovery.py` |
| Pool activation and partially acquired replacement workers | `tests/parallel/test_construction_ownership.py`, `test_replacement_ownership.py`, `test_no_pid_ownership.py` |
| Worker-incarnation revocation before queued sends begin | `tests/parallel/test_zmq_queued_send.py` |
| Native socket setup combined with failed rollback | `tests/parallel/test_zmq_acquisition.py` |
| Retained close, parent queues and environment release | `tests/parallel/test_close_ownership.py`, `test_queue_cleanup.py`, `test_environment_ownership.py` |

The socket-acquisition tests supervise disposable subprocesses because a native
`Context.term()` hang prevents an asyncio watchdog on that same loop from running.
They use real sockets with worker identity doubles; separate integration tests
establish real model-worker exit and replay behavior. Run that native matrix
with either probe-loop policy:

```sh
poetry run pytest tests/parallel/test_zmq_acquisition.py
MLSERVER_TEST_SOCKET_LOOP_POLICY=uvloop poetry run pytest tests/parallel/test_zmq_acquisition.py
```

The default probe policy is standard asyncio. `MLSERVER_TEST_SOCKET_EVIDENCE` can
select a directory for child status/stderr; otherwise pytest's temporary directory
is used. These controls affect tests only. Process/queue tests use local trusted
fixtures and synchronization; they require no downloaded model or GPU.

## Detailed ownership contract

Lifecycle operations remain serialized by model name and by inference pool.
Acquiring the public operation lock accepts a mutation; cancellation while waiting
for that lock has no effect on models. After acceptance, the existing deferred
cancellation boundary returns the operation result or exception despite caller
cancellation. The configured deadline requests cancellation; it is not evidence
that native code, a thread, or a worker process stopped.

| Transition | Publication and ownership |
| --- | --- |
| Replacement or unload accepted | Close admissions for affected instances and wait for their accepted inference within the model-operation deadline. Drain expiry preserves busy instances. |
| Fresh load starts | The registry may expose a not-ready loading entry. |
| Hooks return | Ownership transfers to the returned model, including wrappers. A hook which raises must release resources it has not transferred. |
| Preparation completes | The registry records successful preparation. A worker replacement remains staged until the old generation's unload promotes it. |
| Replacement commits | The prepared replacement is registered before old-instance cleanup. Worker-backed admission waits for confirmation of the worker switch. Cleanup failure preserves the committed instance. |
| Load fails before commit | Only the failed instance is removed. The previous instance and settings remain committed. |
| Runtime preparation exceeds the deadline | The exact preparation task stays owned; the instance is removed from serving, and cleanup waits for preparation to settle. Later mutations join this recovery before changing that name. |
| Unload starts | Serving eligibility is removed before cleanup. A retained cleanup task owns the exact instance independently of its waiter. |
| Cleanup fails | The registry retains the error and instance. Loads report the retained failure, and explicit unload retries cleanup. When a load and its synchronous cleanup both fail with ordinary exceptions, the registry raises `ModelLoadError` with the load error as its cause and the cleanup error in `cleanup_error`. A group containing a fatal exception such as `GeneratorExit` propagates directly if raised by the load or during cleanup of an ordinary load failure. |

Local runtime preparation runs in an owned asyncio task. A blocked event loop
cannot deliver deadlines; a native call must return before Python can act. If an
owned preparation never settles, cleanup and subsequent mutations of that model
name cannot complete. The registry keeps that ownership and does not declare its
resources released. This does not introduce a server termination policy.

Unload-all first drains accepted inference for its selected instances, then joins
unfinished preparation and cleanup. It retries every
settled failed owner and attempts every committed version even if a retry fails.
Failed owners remain tracked; the first retained failure is reported after the
independent attempts finish. A deadline while waiting for uncertain work does not
start those independent mutations. Once instances are selected for bulk removal,
each receives a cleanup owner before the next await, so interruption cannot drop
an instance whose unload coroutine has not started.

Extension hooks must not leave unowned detached native work after returning or
raising. Wrappers must own the resources they replace. Arbitrary detached tasks
created by extensions are not covered by the nested timeout contract.

Custom REST routes bind directly to instances. Load abandonment revokes those
routes immediately, independently of cleanup waiting for native preparation.
Removal matches the instance's bound handlers, preserving committed routes for
other instances. Partial route-registration failure also revokes routes it added.

## Worker recovery

Pool and worker constructors now create lightweight owners. Internal pool users
await `start()` before using a dispatcher; normal `MLServer(settings)` followed
by `await server.start(...)` is unchanged. `InferencePoolRegistry.load_model()`
ensures activation itself, including for dynamic named/environment pools.
The registry retains the pool under its key before activation. Same-key loads
remain serialized. A retained initializing pool is not a committed model.

Activation acquires the response queue and endpoints, then starts the owned
dispatcher/transport before spawning children. Each worker is retained before
queue allocation or `Process.start()`, including a start which raises after
exposing a child. Never-started workers can retire acquired parent queues without
claiming a child exited. SIGCHLD notifies starting and failed owners as well as
active pools. Close prevents later spawning/publication and joins activation
with the existing model-operation bound before attempting independent cleanup.

Initialization failure preserves its primary exception; a secondary cleanup
failure is available as `cleanup_error` and on the retained pool. Confirmed
rollback removes a failed dynamic pool and permits retry. Failed cleanup keeps
the key blocked, its resources/environment retained, and the same close failure
observable to repeated callers. This is a recorded terminal failure, not an
automatic retry or an assertion that resources were released. Native allocation
failures without any returned handle/PID remain subject to the underlying
library's partial-acquisition guarantees; asyncio cannot interrupt blocking native
initialization. Borrowed environments are never deleted.

A pool retains its dispatched update waiter after frontend timeout. It immediately
removes all workers in that pool from routing. New pool mutations and replacement
worker replay join this recovery. Committed replay settings are copied; a fresh
load is added only after worker preparation succeeds, and failed replacements
never enter pending replay. The recovery owner waits for the delivered operation
to settle, then sends an unload (or replacement rollback) and requires its
acknowledgement before restoring surviving workers to routing. Per-message UUIDs
keep late responses separate from later operations. Retired frontend instances
cannot issue a second unload against a newer committed instance.

Worker unload updates target an exact version, including an unversioned instance.
If that attempted instance is absent, cleanup is a no-op; it cannot select a
healthy versioned default. Public versionless unload still selects the default.

A failed rollback or unacknowledged unload leaves the pool quarantined, with its
failure retained and reported by subsequent mutations. Close remains available.
An already dispatched operation which never settles remains owned and quarantined
until close confirms process exit. Other models in the same pool lose availability
during this conservative recovery; their committed configurations are retained.
Other pools remain independent. Update recovery adds no work to successful
predictions.

For an abandoned load delivered to workers, recovery follows this separate flow:

```text
                  update delivered to workers
                       /               \
              required acks       timeout/error/uncertain outcome
                   |                         |
                   v                         v
            staged preparation        quarantine this pool
            (not yet published)       retain committed replay settings
                                             |
                                             v
                                  await original update settlement
                                             |
                                             v
                                  rollback exact attempted instance
                                             |
                                  rollback acknowledged?
                                      /           \
                                    yes            no
                                     |              |
                                     v              v
                           restore confirmed     retain failure and
                           surviving workers     quarantine; close
                           to routing            remains available
```

Dead workers do not return to routing. Replacement replay joins recovery and
uses committed settings, so abandoned preparation cannot become desired state.
If the delivered update never settles, recovery stays owned; close can instead
establish safety through confirmed child exit and parent-resource retirement.

Worker load acknowledgements precede frontend wrapper construction and staging.
Failure in that interval also retires the attempted instance and enters owned,
acknowledged rollback. Caller cleanup must not issue an ordinary unload against
that abandoned candidate: doing so could commit the worker's pending replacement.
The previous committed replay settings survive this precommit failure.

The ZeroMQ parent transport revokes a selected worker instance even if its
forwarded send has not begun on the socket owner loop. The first send step checks
that instance's retained exit status before touching sockets. Exit zero is also
terminal; worker failure is reported as `WorkerStop`, while genuine caller
cancellation remains cancellation. Sockets, pending sends and response ownership
use the same worker identity, so stale cleanup cannot remove a replacement with
the same PID. Retired workers with unfinished queue cleanup also remain distinct
resource owners after PID reuse. Stop-status records are weakly keyed and store
only integers: queued work keeps its selected worker alive until settlement,
then collection can release the record. This adds one constant-time weak-key
status lookup to each ZeroMQ send; response bookkeeping uses weak instance keys in place of PID keys. Empty groups
remain weakly held so a concurrent schedule cannot lose its group during cleanup. Ready sends still avoid an
extra per-request future. No process polling, global inference lock or generation
lease is added.

Socket acquisition has an owner before setting options or connecting. A separate
unregistered-socket inventory retains incomplete handles until native close
succeeds; it is never used to select a socket for inference. Successful setup
transfers ownership to the reply field or the worker's request socket entry.
Setup failure preserves its primary exception and a secondary `cleanup_error`.
Close attempts registered and incomplete sockets independently and enters native
context termination only after all owned socket cleanup succeeds. Failed child
cleanup retains its context, sockets and reply tasks on the worker until release
or confirmed process exit, using the existing worker-failure policy.

Automatic pool retirement also counts staged frontend preparation and pending
replacements. Removing the last committed model cannot close
a pool still needed by an accepted load. Publication, or acknowledged cleanup of
an abandoned load, transfers/releases that owner before automatic retirement is
checked again. An otherwise empty abandoned pool may retire through its retained
close operation, which owns recovery through settlement or confirmed worker exit.
Explicit registry close remains terminal for all preparation.

## Close

Both pool and pool-registry close set closure requested before waiting for locks.
They create one retained cleanup task. Concurrent or repeated callers join it;
cancelling a caller stops only that caller's wait. Completed errors are reported
again. Pool close attempts independent cleanup even after a failure. A failed
pool is retained separately from pools eligible for new loads.

Partial acquisition determines which retirement actions are valid:

```text
                     retained Worker owner
                       /              \
                  no PID             PID exposed
                     |                    |
                     |             stop / bounded escalation
                     |                    |
                     |              confirm child exit
                     |                    |
                     +---------+----------+
                               |
                               v
                   retire parent queues/feeders
                       /              \
                    success          failure
                       |                |
                       v                v
                 release owner     retain owner/error and
                                   dependent files
```

A failed exit confirmation stays owned too and does not advance to the
confirmed-exit branch. A never-started candidate can own real queues, but has no
child to stop, kill or join. After workers retire, dispatcher reader and socket
cleanup must also succeed before endpoint directories and owned environments can
be released. Socket close failure retains its native handle and prevents entry
into blocking context termination. A successful child exit alone proves none of
those parent-resource releases.

Pool lifecycle-lock draining uses `model_operation_timeout`. Replica-wide inference
draining uses `shutdown_drain_timeout`. Worker shutdown uses
`parallel_workers_timeout` for graceful stop, then kill and bounded join. A worker
reference is retained if exit cannot be confirmed. These are cooperative Python
deadlines, not hard interruption of blocking native code or extension hooks.
After transport and worker shutdown, retained model preparation and remaining
inference owners (including declared iterator finalization) have separate joins,
each bounded by `shutdown_cleanup_timeout`. This setting is not a combined
shutdown deadline.
Normal server shutdown and startup-error cleanup await registry close. The
signal-driven CLI path retains shutdown ownership through startup settlement
and final pool cleanup, even when the transport tasks have already finished.
Direct cancellation of a close waiter is tested separately from normal SIGTERM
shutdown and its process/semaphore cleanup.

Worker restart and recovery tasks use an explicit independent timeout context.
Awaited nested operations retain the existing shared timeout. Extension authors
spawning detached lifecycle work must give it an independent boundary and retain
its owner; inheriting a nested context does not create independent ownership.

Restart obligations wait for staged publication and recovery outside the pool
lock and initialization deadline. Actual spawn/replay retains its configured
deadline. Permanent spawn/replay failures are logged without an automatic
retry loop; temporary model-capacity rejection follows the pool-owned bounded
backoff policy described in the memory-reservation contract. Close cancels
pending dependency/lock waiters and joins accepted startup, retaining any
unresolved worker owner instead of allowing late publication.
After startup settles, a final bounded sweep collects children which registered
after the first sweep. Close preserves earlier cleanup failures even if this
additional sweep succeeds.

A replacement PID is owned immediately after spawn, before dispatcher registration
can wait. This startup inventory is separate from routing and lifecycle broadcasts.
SIGCHLD records confirmed exit there even before registration; close includes those
children in its cleanup inventory. Retirement completion is recorded only after
parent endpoints and feeder threads are released, and failed retirement can retry.
An exit code alone never proves retirement. Empty replay also checks for exit before
readiness and uses the normal worker-stop path if polling observes death first.
Forced registration waits exercise defensive hardening; current serialized callers
do not normally prolong that interval. Initialization still has one bounded attempt.

If a killed worker leaves the response reader blocked, dispatcher shutdown reports
that reader as unrecoverable after a bounded thread join and retains the owner.
Python cannot forcibly terminate such a thread. This change does not add a policy
for killing the server process; an operator must handle an unrecoverable shutdown.

Environment extraction uses a retained task because its thread cannot be cancelled.
Retries join that task; they cannot treat a partial directory as a usable environment.
An incomplete marker also prevents reuse after the owner process exits. Failed
extractions retain their error and require removal of the incomplete directory
before retrying in a new registry. Close bounds its wait for extraction and reports
any unsettled owner without cancelling the underlying thread.

Successful pool close explicitly releases its extracted directory after resource
cleanup, before the pool key can be reused. Release revokes deletion authority on
retained old environment objects; collection cannot delete a later extraction.
Failed close retains that authority and blocks reuse. Borrowed directories are
never deleted, and worker copies cannot release their parent's directory.

Cancelling an owned local cleanup task also preserves its preparation reference.
A retry joins preparation before releasing resources. If preparation itself is
cancelled by external code, native completion cannot be established: cleanup
reports the uncertain state and keeps the owner rather than unloading concurrently.

SIGCHLD scheduling explicitly wakes the event loop. Scheduling a task from a raw
Python signal handler alone can leave a standard asyncio selector asleep until
unrelated IO or a timer, delaying worker exit handling and reconciliation.

When a frontend hook substitutes a model or changes its version, registration and
rollback follow instance identity. Earlier keys are removed, the previous committed
instance survives precommit failure, and default selection includes healthy sibling
versions. If preparation targets an already committed version, that target also
survives precommit failure. Publication retires both displaced instances and gives
each a cleanup owner before awaiting either; cleanup failure preserves publication.
Hooks must finalize the worker-visible identity before worker preparation;
renaming a worker model after dispatch is outside this ownership contract.

Confirmed worker exit releases child resources but does not settle parent queue
writers. Pool shutdown and worker retirement close obsolete parent readers only
after exit, then join each feeder with a bound before releasing its owner. A feeder
which cannot stop remains owned and reported. This also prevents interpreter-exit
queue finalizers from silently waiting on a dead consumer.

The feeder and retirement owner serialize closure of each parent reader. Native
descriptor close can release the GIL between checking and clearing the handle;
concurrent close calls could otherwise close the same descriptor twice. The lock
is installed before the feeder starts and adds no work to prediction dispatch.
