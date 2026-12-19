# Multi-cloud Batch execution

The cloud layer routes a seeded, reproducible term-life projection through AWS
Batch, Azure Batch or Google Cloud Batch. Existing actuarial APIs and the local
benchmark runners retain their behavior. Deployments must supply their own
queues, pools, registries, identities and account/region configuration.

## Components

- `cloud_dispatch.py` evaluates offers and enforces estimated cost, deadline,
  location, authorization, quota, backend and memory constraints. Standard
  minimizes estimated total cost. Rush minimizes estimated completion time.
- `cloud_batch.py` implements provider observations, submission, correlated
  lookup, status and cancellation. Provider calls use injected clients.
- `cloud_clients.py` creates optional AWS SDK and authenticated Azure/Google
  REST clients using the caller's cloud credentials. AWS submission transport
  retries are disabled because AWS Batch job names are not unique.
- `cloud_jobs.py` uses a durable SQLite database to preserve requests, decisions,
  attempt IDs, provider IDs, states, estimated costs and observed lifecycle times.
- `cloud_worker.py` runs the existing actuarial projection inside one container.
  It accepts an explicit CPU or GPU execution mode, seeded synthetic inputs and
  the actuarial assumptions. The worker emits a JSON summary with four PV means,
  four checksums, execution timings, and the adaptive report when requested.

### Capacity observations

| Provider | Live observations | Configuration supplied by operator |
| --- | --- | --- |
| AWS Batch | Queue state and scheduling policy, enabled compute environments and max vCPUs, paginated pending/runnable jobs, optional Service Quotas + CloudWatch quota utilization | Region-matched Batch client, queue, pinned job definition, required vCPUs, calibrated worker profile, quota service/code if available, fair-share identifier if applicable |
| Azure Batch | Pool state and task slots, scheduling-enabled nodes, exclusive free nodes, target size, active jobs | Correct regional Batch account endpoint, container-capable pool, image digest, permissions, current quota gate |
| Google Cloud Batch | Regional Compute Engine quota and optional project quota, paginated Batch queue | Project/region, machine type, worker image, service account, all relevant quota metrics and minimum resource units; GPU profiles require accelerator and global quotas |

All observations are estimates. Unknown or unavailable capacity cannot be
selected. AWS and Google managed workers are marked queued because the APIs
provide scheduling and quota information rather than a reserved VM. Azure is
marked ready when a schedulable node has no running slots. The queue delay is the
configured baseline plus a calibrated per-waiting-job penalty; pricing,
throughput, memory and data locality come from the operator's workload profile.
A quota gate is an explicit prevalidated policy input when independent live
account usage is unavailable. If the AWS optional quota probe is configured,
missing or stale usage metrics make the offer ineligible. Quota and scheduling
observations cannot guarantee that a provider will accept or start a job.

For production, separately verify that the queue definition, node SKU, driver,
image, identity and region actually satisfy the configured profile. Azure Batch
accounts are explicitly mapped to regions by the operator. Azure's automatic
Job Manager task is used to create the job and its single projection in one API
call. Use a dedicated pool for this contract because provider recovery of a Job
Manager task can displace other tasks or replay execution. The worker is
reproducible and identifies each logical attempt in its output. AWS fair-share
Rush priority overrides are used only if the queue has a scheduling policy and a
share identifier is configured. Google and Azure map Rush to provider priority.

## Worker images

Build in the repository root; these commands only create local Docker images.

```bash
docker build -f infra/cloud/Dockerfile -t monte-worker:cpu .
docker build -f infra/cloud/Dockerfile --build-arg 'INSTALL_EXTRA=[worker-gpu]' -t monte-worker:gpu .
```

The GPU extra installs CuPy and its CUDA component wheels. The host must expose
an NVIDIA GPU with a compatible driver. Choose one worker mode for each profile:
`single_cpu`, `multicore_cpu` with `cpu_workers`, `fixed_gpu`, or `adaptive_gpu`
(the adaptive mode uses the existing Stage 4 adaptive engine). Supply throughput
measurements and memory limits appropriate to the chosen mode and hardware.
For AWS, register an ECS-compatible Batch container job definition that uses the
image and `python -m monte_carlo_accelerator.cloud_worker`; enable GPU resource
requirements on GPU definitions. Azure uses a container-capable Linux Batch pool.
Google configures a one-task VM job with the GPU and driver selection as needed.
Publish immutable image digests to the destination registries during the approved
cloud deployment phase.

A standalone CPU worker can be checked without networking:

```bash
docker run --rm --network none \
  -e MONTE_JOB_ID=smoke -e MONTE_ATTEMPT_ID=local-1 -e MONTE_BACKEND=cpu \
  -e MONTE_POLICIES=10 -e MONTE_SCENARIOS=5 -e MONTE_YEARS=2 \
  -e MONTE_PORTFOLIO_SEED=17 -e 'MONTE_ASSUMPTIONS={"projection_years":2}' \
  monte-worker:cpu
```

## Configure and submit

Install the optional controller dependencies with `pip install -e '.[cloud,dev]'`.
Use an approved login or workload identity for each provider. For example:

```python
from monte_carlo_accelerator.cloud_batch import (
    AwsBatchAdapter, AwsPool, AzureBatchAdapter, AzurePool, GoogleBatchAdapter, GooglePool,
)
from monte_carlo_accelerator.cloud_clients import aws_batch_client, azure_batch_client, google_batch_clients
from monte_carlo_accelerator.cloud_dispatch import JobRequest, WorkerOffer, Workload
from monte_carlo_accelerator.cloud_jobs import JobTracker
from monte_carlo_accelerator.models import ActuarialAssumptions

# Example configuration only. Replace queue, account, project, image digest,
# quota information, rates and performance measurements before any live submission.
def profile(provider, region, pool):
    return WorkerOffer(provider, region, pool, "cpu", "unknown", True, True,
                       True, 16, 1_000_000, .35, queue_seconds=20)

aws = AwsBatchAdapter({"ap-south-1": aws_batch_client("ap-south-1")}, [
    AwsPool(profile("aws", "ap-south-1", "cpu"), "cpu-queue", "worker:1", 2),
])
azure = AzureBatchAdapter({"centralindia": azure_batch_client("https://YOUR-ACCOUNT.centralindia.batch.azure.com")}, [
    AzurePool(profile("azure", "centralindia", "cpu"), "cpu-pool", "YOUR-IMAGE-DIGEST"),
])
batch, compute = google_batch_clients()
google = GoogleBatchAdapter(batch, compute, [
    GooglePool(profile("gcp", "asia-south1", "cpu"), "YOUR-PROJECT", "YOUR-IMAGE-DIGEST",
               "n1-standard-4", 4, 8192, {"CPUS": 4}, "YOUR-WORKER-SERVICE-ACCOUNT"),
])
tracker = JobTracker("jobs.sqlite3", [aws, azure, google])
job = JobRequest("caller-unique-job-id", Workload(10_000, 1_000, 30),
                 priority="rush", budget_usd=2, deadline_seconds=600,
                 allowed_locations=frozenset({("aws", "ap-south-1"), ("azure", "centralindia"), ("gcp", "asia-south1")}),
                 portfolio_seed=17, assumptions=ActuarialAssumptions(projection_years=30))
# This is an actual submission when the configured clients are live:
# record = tracker.dispatch(job)
```

`tracker.register(job)` stores the request without a provider call. Registration
with the same ID and changed request is rejected. `tracker.dispatch(job)` plans,
claims and submits the highest-ranked offer. Confirmed rejection allows another
eligible destination. `tracker.dispatch(job, retry_rejected=True)` explicitly
reconsiders previously confirmed rejections after configuration or capacity changes.
`tracker.get(job_id)`, `tracker.list_jobs()` and `tracker.decision_history(job_id)`
return durable state. Run `tracker.reconcile(job_id)` periodically for nonterminal
jobs, including after controller restart. The SQLite database must be on durable
storage on one host; distributed controllers require a shared transactional ledger.

A crash or uncertain send leaves the job in `submitting`. The controller can
recover a confirmed provider ID via the attempt correlation ID. A missing lookup
is inconclusive, so the claim is preserved until positive reconciliation or an
operator resolves it. This also means that a crash before the network call may
require manual investigation. Use the durable tracker for submissions; the lower
level `dispatch_job`/adapter APIs are useful for isolated tests but have no
persistent claim to recover an uncertain submission.

`tracker.cancel(job_id)` durably requests cancellation. AWS and Azure require an
actual terminal cancellation indication; Google uses its cancellation operation
and terminal job state. A genuine worker failure remains failed even if a cancel
was requested. The controller never uses a missing job observation as proof that
an attempt was stopped. Once cancellation has been confirmed and incurred cost
is known, `tracker.reroute_cancelled(job_id, spent_usd=...)` tries a different pool
within the original remaining time and budget. Provider job success is tracked as
such. The separate worker output needs to be collected and checked before
publishing a verified simulation result. Shared object storage, external portfolio
objects, actual billing reconciliation and a multi-host database are future work.

## Local verification

```bash
python -m pytest -q
MONTE_LOCAL_HTTP_TEST=1 python -m pytest tests/test_local_http_batch.py -q
```

The default suite tests decision policies, capacity API fixtures, error handling,
provider correlation, concurrency, crash recovery, cancellation, retries and
real CPU calculations. The optional loopback HTTPS integration drives Azure and
Google request shapes through simulated REST services that execute the actual
CPU projection; it verifies equal cash-flow checksums. It creates no Azure or
Google resources.

### AWS private image pull and Docker-backed worker execution

The official AWS Emulator test pins its endpoint to loopback and asserts the
emulator's all-zero account before creating simulated resources. Start the latest
local emulator with telemetry disabled. Install the local integration extras:

```bash
python -m pip install -e '.[cloud,dev,local-batch-test]'
docker build -f infra/cloud/Dockerfile -t monte-worker:cpu .
docker image save monte-worker:cpu -o /tmp/monte-worker.tar

image_uri=$(python infra/cloud/seed_emulator_ecr.py --port 9297 \
  --archive /tmp/monte-worker.tar)
MONTE_AWS_EMULATOR_PORT=9297 MONTE_AWS_EMULATOR_IMAGE="$image_uri" \
  MONTE_MOTO_BATCH_IMAGE=monte-worker:cpu MONTE_LOCAL_HTTP_TEST=1 \
  python -m pytest -q
```

The seeding script loads a single modern Docker-save OCI archive into emulated
ECR through `InitiateLayerUpload`, `UploadLayerPart`, `CompleteLayerUpload` and
`PutImage`. It validates the archive's SHA-256 blob digests and always uses the
verified loopback emulator account. This avoids the registry HTTP manifest PUT
that returned 405 in release 1.0.1325.

The official emulator integration exercises two paths. The control-plane test
submits and cancels a job and verifies its durable correlation. The image-pull
test creates a private subnet with ECR API and Docker interface endpoints and an
S3 gateway endpoint, with VPC DNS support and hostnames enabled. It uses the
local image URI, verifies the ECS task's resolved image digest matches ECR, and
checks that a Python startup probe completed and logged the job and attempt IDs.
No internet route or public IP is needed for this private registry path.

The official emulator embeds a restricted Python interpreter rather than
executing an arbitrary native Docker image. Running the real worker after the
image pull succeeded reached Python but failed to import the installed Monte
Carlo module. The emulator's [ECS container runtime source](https://github.com/aws/aws-emulator/blob/2384fcc4c9e5bd89ef8a103d0b5a4301de8009be/services/service-com-amazonaws-ecs-amazonec2containerservicev20141113/src/state/container_runtime.rs)
explains this boundary. Therefore the real worker lifecycle is separately tested
using [Moto's Docker-backed Batch execution](https://docs.getmoto.org/en/latest/docs/services/batch.html).
Moto uses a locally built image, starts an actual network-disabled Docker job,
and exposes its output through Batch and CloudWatch Logs. The integration
verifies the zero exit code, correlated durable job state, identical four PV
component checksums and numerical parity against the direct CPU projection.
The test is opt-in via `MONTE_MOTO_BATCH_IMAGE`; it refuses to pull an absent image.

Both emulators run locally. No AWS, Azure or Google Cloud resources are created.
Actual GPU execution, production identity policies and real provider deployments
require later approved hardware and cloud smoke tests.

Verified locally on December 19, 2026, against the Stage 5 release base:

- 207 tests passed with every local integration enabled.
- AWS Emulator 1.0.1325 completed the private ECR image-pull and Python probe,
  matching the resolved ECS image digest to ECR and logging the correlation IDs.
  The separate submission/cancellation test also passed.
- Moto 5.2.7 executed the actual CPU worker image in Docker with networking
  disabled; Batch reported success and zero exit status, and the four PV means
  and checksums matched the direct projection.
- Azure and Google loopback HTTPS simulations executed actual CPU projections
  with matching checksums. The GPU image built and imported CuPy locally,
  but no NVIDIA device was available to exercise GPU calculations.
