# Multi-cloud dispatch decision engine

The routing module `monte_carlo_accelerator.cloud_dispatch` implements the
provider-neutral decision and submission loop from the cloud architecture proposal.
It runs locally using observations supplied by AWS, Azure and Google Cloud adapters.
The existing CPU/GPU projection entry points are unchanged.

## Job and offer contracts

- A `JobRequest` identifies an existing immutable job manifest by `job_id` and
  supplies policy count, scenarios, projection years, expected input/output GB
  and minimum compatible worker memory. Standard is the default priority.
- Constraints can require CPU or GPU, specify permitted provider-region pairs,
  set a maximum estimated USD cost and specify seconds remaining to completion.
- Each `WorkerOffer` identifies one provider/region/pool and supplies throughput,
  memory, availability, quota, authorization, compatibility, prices and delays.
  Unknown or unavailable capacity is ineligible. A queued offer is eligible if
  the queue delay is estimated and the other constraints pass.

Compute time is fixed overhead plus policies × scenarios × years divided by
throughput. Completion time adds queue, startup and transfer time. Estimated
cost includes compute and startup billed at hourly rate (subject to the minimum
billable duration), input/output transfer charges and other job-specific fees.
The offer must include any additional billed transfer time, storage, rounding or
charges in its estimates. Prices and throughput are supplied by the adapter and
should be calibrated for its actual workload, hardware and region.

Standard orders by estimated total cost then completion time. Rush reverses
those two criteria. Equal scores prefer ready capacity and then the stable
provider/region/pool identifier. Budget, deadline, hardware, permissions,
locations and capacity are hard filters. Each candidate's estimates and rejection
reasons remain available for inspection, including when no route is possible.

```python
from monte_carlo_accelerator.cloud_dispatch import (
    JobRequest, Workload, WorkerOffer, plan_dispatch,
)

job = JobRequest("projection-123", Workload(10_000, 1_000, 30),
                 priority="rush", budget_usd=2, deadline_seconds=600)
# Illustrative observations, not vendor prices or measured performance.
offers = [
    WorkerOffer("aws", "ap-south-1", "cpu", "cpu", "ready", True, True,
                True, 16, 1_000_000, 0.35),
    WorkerOffer("gcp", "asia-south1", "gpu", "gpu", "queued", True, True,
                True, 16, 10_000_000, 0.75, queue_seconds=35),
]
decision = plan_dispatch(job, offers)
print(decision.explanation)
```

## Submission and fallback

Implement `ProviderAdapter.offers(job)` to return current job-specific offers
and `ProviderAdapter.submit(job, offer)` to submit the immutable job contract
using the selected pool and return its provider job ID. Call `dispatch_job(job,
adapters)` to collect offers, rank them and submit. A provider can raise
`ProviderUnavailableError` during observation without preventing other providers
from participating. `SubmissionRejectedError` confirms no provider job was
created or started, so the next eligible offer can be tried. Timeouts, unknown
submission state and other errors propagate for reconciliation. An explicit GPU
request never falls back to CPU. The result records the actual destination and
all confirmed rejections and deadline skips, including when no submission succeeds.
Before each submission it checks remaining deadline against elapsed dispatch time.

For durable submission, restart recovery, capacity observations and cancellation,
see [CLOUD_BATCH.md](CLOUD_BATCH.md), which documents the implemented AWS, Azure
and Google Batch adapters and SQLite tracker. The standalone decision engine
remains usable for previews without credentials or provider submission.
