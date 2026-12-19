"""AWS, Azure and Google Batch adapters for preconfigured worker destinations."""

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from math import isfinite
from time import time
import json
from typing import Callable, Protocol
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler
from uuid import NAMESPACE_URL, uuid4, uuid5

from .cloud_dispatch import (
    Destination, JobRequest, SubmissionRejectedError, WorkerOffer,
)
from .models import ActuarialAssumptions


CANCEL_REASON = "Monte Carlo cancellation requested"


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str = ""):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


class JsonClient(Protocol):
    def request(self, method: str, path: str, *, params=None, body=None) -> dict: ...


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class JsonHttpClient:
    """Authenticated JSON REST client. Tokens come from a caller-owned credential.

    Pagination links must stay on the configured origin; redirects are disabled.
    Submission requests are intentionally never retried by this transport.
    """

    def __init__(self, endpoint: str, token: Callable[[], str], *, timeout=30, ssl_context=None):
        parsed = urlsplit(endpoint)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.path not in ("", "/"):
            raise ValueError("endpoint must be an HTTPS origin")
        self.endpoint = endpoint.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.opener = build_opener(_NoRedirect(), HTTPSHandler(context=ssl_context))

    def request(self, method: str, path: str, *, params=None, body=None) -> dict:
        url = path if path.startswith("https://") else self.endpoint + path
        parsed = urlsplit(url)
        if (parsed.scheme, parsed.netloc) != ("https", urlsplit(self.endpoint).netloc):
            raise ValueError("cross-origin API request refused")
        if params:
            url += ("&" if parsed.query else "?") + urlencode(params)
        encoded = None if body is None else json.dumps(body).encode()
        request = Request(url, data=encoded, method=method, headers={
            "Authorization": f"Bearer {self.token()}", "Content-Type": "application/json",
        })
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = response.read()
                return json.loads(data) if data else {}
        except HTTPError as error:
            # Avoid persisting response payloads, which can contain sensitive configuration.
            raise ApiError(error.code, error.reason) from error


@dataclass(frozen=True)
class CapacityObservation:
    offer: WorkerOffer
    queued_jobs: int | None
    free_slots: int | None
    detail: str
    observed_at: float = field(default_factory=time)


@dataclass(frozen=True)
class BatchStatus:
    state: str  # queued, running, succeeded, failed, cancelled, missing, unknown
    detail: str = ""


@dataclass(frozen=True)
class AwsPool:
    profile: WorkerOffer
    queue: str
    job_definition: str
    vcpus: int
    queue_penalty_seconds: float = 30
    quota_service: str = "ec2"
    quota_code: str | None = None
    share_identifier: str | None = None


@dataclass(frozen=True)
class AzurePool:
    profile: WorkerOffer
    pool_id: str
    image: str
    task_slots: int = 1
    queue_penalty_seconds: float = 30


@dataclass(frozen=True)
class GooglePool:
    profile: WorkerOffer
    project: str
    image: str
    machine_type: str
    vcpus: int
    memory_mib: int
    quota_requirements: dict[str, float]
    service_account: str
    accelerator_type: str | None = None
    accelerator_count: int = 0
    queue_penalty_seconds: float = 30
    global_quota_requirements: dict[str, float] | None = None


def worker_environment(job: JobRequest, backend: str, attempt_id: str, *, mode=None, workers=1) -> dict[str, str]:
    """Provide the same reproducible synthetic projection contract to every worker."""
    default_mode = "fixed_gpu" if backend == "gpu" else "multicore_cpu" if workers > 1 else "single_cpu"
    environment = {
        "MONTE_JOB_ID": job.job_id, "MONTE_ATTEMPT_ID": attempt_id,
        "MONTE_BACKEND": backend, "MONTE_MODE": mode or default_mode,
        "MONTE_CPU_WORKERS": str(workers), "MONTE_POLICIES": str(job.workload.policies),
        "MONTE_SCENARIOS": str(job.workload.scenarios), "MONTE_YEARS": str(job.workload.years),
        "MONTE_PORTFOLIO_SEED": str(job.portfolio_seed),
        "MONTE_ASSUMPTIONS": json.dumps(asdict(job.assumptions or ActuarialAssumptions(projection_years=job.workload.years)), allow_nan=False),
    }
    if job.portfolio_input is not None:
        environment["MONTE_PORTFOLIO_INPUT"] = json.dumps(asdict(job.portfolio_input))
    return environment


class BatchAdapter:
    """Shared facade compatible with the decision engine's ProviderAdapter."""
    provider: str

    def __init__(self, pools):
        self.pools = {pool.profile.destination: pool for pool in pools}
        for pool in pools:
            if not isfinite(pool.queue_penalty_seconds) or pool.queue_penalty_seconds < 0:
                raise ValueError("queue penalty must be finite and nonnegative")
        if len(self.pools) != len(pools) or any(key[0] != self.provider for key in self.pools):
            raise ValueError("pool destinations must be unique and match the adapter")

    def observe(self, job: JobRequest) -> tuple[CapacityObservation, ...]:
        observations = []
        for pool in self.pools.values():
            try:
                observations.append(self._observe(pool))
            except Exception as error:
                # A single failed observation cannot make a pool eligible or hide healthy pools.
                unknown = replace(pool.profile, availability="unknown", quota_available=False)
                observations.append(CapacityObservation(unknown, None, None, type(error).__name__))
        return tuple(observations)

    def offers(self, job: JobRequest):
        return tuple(item.offer for item in self.observe(job))

    def submit(self, job: JobRequest, offer: WorkerOffer) -> str:
        return self.submit_attempt(job, offer.destination, "mc-" + uuid4().hex)

    def submit_attempt(self, job: JobRequest, destination: Destination, attempt_id: str) -> str:
        raise NotImplementedError

    def lookup(self, destination: Destination, attempt_id: str) -> str | None:
        raise NotImplementedError

    def status(self, destination: Destination, provider_id: str) -> BatchStatus:
        raise NotImplementedError

    def cancel(self, destination: Destination, provider_id: str, *, request_id: str | None = None) -> str | None:
        raise NotImplementedError

    def cancellation_complete(self, destination: Destination, reference: str) -> bool:
        raise NotImplementedError


def _profile(pool, availability, quota, queued=0):
    return replace(pool.profile, availability=availability,
                   quota_available=pool.profile.quota_available and quota,
                   queue_seconds=pool.profile.queue_seconds + queued * pool.queue_penalty_seconds)


def _aws_pages(client, operation, key, **kwargs):
    paginator = client.get_paginator(operation)
    for page in paginator.paginate(**kwargs):
        yield from page[key]


class AwsBatchAdapter(BatchAdapter):
    provider = "aws"

    def __init__(self, clients: dict, pools: list[AwsPool], *, quota_clients=None, monitoring_clients=None):
        super().__init__(pools)
        self.clients = clients  # region -> boto3 Batch client, configured with zero retries for SubmitJob
        self.quota_clients = quota_clients or {}
        self.monitoring_clients = monitoring_clients or {}
        if any(pool.vcpus <= 0 for pool in pools):
            raise ValueError("AWS pool vcpus must be positive")
        for region, client in clients.items():
            meta = getattr(client, "meta", None)
            if meta is not None:
                if meta.region_name != region:
                    raise ValueError("AWS client region does not match configured destination")
                if meta.config.retries.get("total_max_attempts") != 1:
                    raise ValueError("AWS Batch clients must disable automatic submission retries")

    def _client(self, destination):
        return self.clients[destination[1]]

    def _account_quota(self, pool):
        if pool.quota_code is None:
            return pool.profile.quota_available, "configured quota gate"
        region = pool.profile.region
        quota = self.quota_clients[region].get_service_quota(ServiceCode=pool.quota_service, QuotaCode=pool.quota_code)["Quota"]
        metric = quota.get("UsageMetric")
        if not metric:
            return False, "account quota utilization unknown"
        statistic = metric.get("MetricStatisticRecommendation", "Maximum")
        now = datetime.now(timezone.utc)
        points = self.monitoring_clients[region].get_metric_statistics(
            Namespace=metric["MetricNamespace"], MetricName=metric["MetricName"],
            Dimensions=[{"Name": key, "Value": value} for key, value in metric["MetricDimensions"].items()],
            StartTime=now - timedelta(minutes=10), EndTime=now, Period=60, Statistics=[statistic],
        )["Datapoints"]
        # The newest reported sample must be recent; missing data is never zero usage.
        if not points:
            return False, "account quota utilization unknown"
        point = max(points, key=lambda sample: sample["Timestamp"])
        if point["Timestamp"] < now - timedelta(minutes=5):
            return False, "account quota utilization stale"
        headroom = quota["Value"] - point[statistic]
        return headroom >= pool.vcpus, f"account vCPU quota headroom {headroom:g}"

    def _observe(self, pool):
        client = self._client(pool.profile.destination)
        queues = client.describe_job_queues(jobQueues=[pool.queue])["jobQueues"]
        if len(queues) != 1 or queues[0]["state"] != "ENABLED" or queues[0]["status"] != "VALID":
            return CapacityObservation(_profile(pool, "unavailable", False), None, None, "queue disabled or invalid")
        if bool(queues[0].get("schedulingPolicyArn")) != bool(pool.share_identifier):
            return CapacityObservation(_profile(pool, "unavailable", False), None, None, "queue scheduling policy mismatch")
        ids = [entry["computeEnvironment"] for entry in queues[0]["computeEnvironmentOrder"]]
        environments = client.describe_compute_environments(computeEnvironments=ids)["computeEnvironments"]
        usable = [env["computeResources"] for env in environments
                  if env["state"] == "ENABLED" and env["status"] == "VALID" and "computeResources" in env]
        capacity = any(resources["maxvCpus"] >= pool.vcpus for resources in usable)
        queued = sum(1 for state in ("SUBMITTED", "PENDING", "RUNNABLE")
                     for _ in _aws_pages(client, "list_jobs", "jobSummaryList", jobQueue=pool.queue, jobStatus=state))
        quota, quota_detail = self._account_quota(pool)
        return CapacityObservation(_profile(pool, "queued" if capacity and quota else "unavailable", capacity and quota, queued),
                                   queued, None, f"managed compute limit and job backlog; {quota_detail}; no slot reservation")

    def submit_attempt(self, job, destination, attempt_id):
        pool = self.pools[destination]
        client = self._client(destination)
        priority = {} if pool.share_identifier is None else {
            "shareIdentifier": pool.share_identifier, "schedulingPriorityOverride": 100 if job.priority == "rush" else 0,
        }
        try:
            # SubmitJob has no idempotency token and job names are not unique.
            return client.submit_job(jobName=attempt_id, jobQueue=pool.queue,
                                     jobDefinition=pool.job_definition,
                                     containerOverrides={"environment": [
                                         {"name": k, "value": v} for k, v in worker_environment(job, pool.profile.backend, attempt_id, mode=pool.profile.execution_mode, workers=pool.profile.cpu_workers).items()
                                     ]}, retryStrategy={"attempts": 1}, tags={"monte-attempt": attempt_id}, **priority)["jobId"]
        except client.exceptions.ClientException as error:
            raise SubmissionRejectedError("AWS Batch rejected submission") from error
        except Exception as error:
            code = getattr(error, "response", {}).get("Error", {}).get("Code")
            if code in {"AccessDenied", "AccessDeniedException"}:
                raise SubmissionRejectedError("AWS Batch denied submission authorization") from error
            raise

    def lookup(self, destination, attempt_id):
        pool = self.pools[destination]
        jobs = [entry for entry in _aws_pages(self._client(destination), "list_jobs", "jobSummaryList",
                                             jobQueue=pool.queue, filters=[{"name": "JOB_NAME", "values": [attempt_id]}])
                if entry["jobName"] == attempt_id]
        if len(jobs) > 1:
            raise RuntimeError("multiple AWS Batch jobs match the attempt; reconcile manually")
        return jobs[0]["jobId"] if jobs else None

    def status(self, destination, provider_id):
        jobs = self._client(destination).describe_jobs(jobs=[provider_id])["jobs"]
        if not jobs:
            return BatchStatus("missing")
        job = jobs[0]
        state = {"SUBMITTED": "queued", "PENDING": "queued", "RUNNABLE": "queued", "STARTING": "queued",
                 "RUNNING": "running", "SUCCEEDED": "succeeded", "FAILED": "failed"}.get(job["status"], "unknown")
        reason = job.get("statusReason", "")
        if state == "failed" and (job.get("isCancelled") or job.get("isTerminated") or reason == CANCEL_REASON):
            state = "cancelled"
        return BatchStatus(state, reason)

    def cancel(self, destination, provider_id, *, request_id=None):
        self._client(destination).terminate_job(jobId=provider_id, reason=CANCEL_REASON)


class AzureBatchAdapter(BatchAdapter):
    provider = "azure"
    api_version = "2025-06-01"

    def __init__(self, clients: dict[str, JsonClient], pools: list[AzurePool]):
        super().__init__(pools)
        self.clients = clients
        if any(pool.task_slots <= 0 for pool in pools):
            raise ValueError("Azure pool task_slots must be positive")

    def _request(self, destination, method, path, *, body=None):
        params = None if "?" in path else {"api-version": self.api_version}
        return self.clients[destination[1]].request(method, path, params=params, body=body)

    def _list(self, destination, path):
        while path:
            page = self._request(destination, "GET", path)
            yield from page.get("value", [])
            path = page.get("odata.nextLink") or page.get("@odata.nextLink")

    def _observe(self, pool):
        dest = pool.profile.destination
        path = f"/pools/{pool.pool_id}"
        info = self._request(dest, "GET", path)
        if info.get("state") != "active":
            return CapacityObservation(_profile(pool, "unavailable", False), None, None, "pool not active")
        slots_per_node = info.get("taskSlotsPerNode", 1)
        nodes = list(self._list(dest, path + "/nodes"))
        usable_nodes = [node for node in nodes if node.get("schedulingState") == "enabled"
                        and node.get("state") in ("idle", "running") and "runningTaskSlotsCount" in node]
        free = sum(1 for node in usable_nodes if node["runningTaskSlotsCount"] == 0 and slots_per_node >= pool.task_slots)
        desired = info.get("targetDedicatedNodes", 0) + info.get("targetLowPriorityNodes", 0)
        # Do not assume autoscaling or quota is available simply because a pool exists.
        viable = slots_per_node >= pool.task_slots and bool(usable_nodes or desired > len(nodes))
        jobs = sum(1 for job in self._list(dest, "/jobs") if job.get("poolInfo", {}).get("poolId") == pool.pool_id
                   and job.get("state") == "active")
        availability = "ready" if free else "queued" if viable else "unavailable"
        return CapacityObservation(_profile(pool, availability, viable, 0 if free else jobs), jobs, free,
                                   "observed task slots and active jobs; configured account quota gate")

    def submit_attempt(self, job, destination, attempt_id):
        pool = self.pools[destination]
        env = worker_environment(job, pool.profile.backend, attempt_id, mode=pool.profile.execution_mode, workers=pool.profile.cpu_workers)
        body = {"id": attempt_id, "poolInfo": {"poolId": pool.pool_id}, "priority": 100 if job.priority == "rush" else 0,
                "metadata": [{"name": "monte-attempt", "value": attempt_id}],
                "jobManagerTask": {"id": "projection", "commandLine": "python -m monte_carlo_accelerator.cloud_worker",
                                   "containerSettings": {"imageName": pool.image}, "killJobOnCompletion": True,
                                   "runExclusive": True, "requiredSlots": pool.task_slots, "constraints": {"maxTaskRetryCount": 0},
                                   "environmentSettings": [{"name": k, "value": v} for k, v in env.items()]}}
        try:
            self._request(destination, "POST", "/jobs", body=body)
        except ApiError as error:
            if error.status == 409 and self.lookup(destination, attempt_id):
                return attempt_id
            if error.status in (400, 401, 403, 404, 422):
                raise SubmissionRejectedError("Azure Batch rejected submission") from error
            raise
        return attempt_id

    def lookup(self, destination, attempt_id):
        try:
            job = self._request(destination, "GET", f"/jobs/{attempt_id}")
        except ApiError as error:
            if error.status == 404:
                return None
            raise
        if not any(item.get("name") == "monte-attempt" and item.get("value") == attempt_id for item in job.get("metadata", [])):
            raise RuntimeError("Azure Batch job correlation mismatch")
        return attempt_id

    def status(self, destination, provider_id):
        try:
            job = self._request(destination, "GET", f"/jobs/{provider_id}")
        except ApiError as error:
            if error.status == 404:
                return BatchStatus("missing")
            raise
        if job.get("state") == "terminating":
            return BatchStatus("unknown", "job terminating")
        try:
            task = self._request(destination, "GET", f"/jobs/{provider_id}/tasks/projection")
        except ApiError as error:
            if error.status != 404:
                raise
            task = {}
        state = task.get("state")
        if job.get("state") == "completed":
            execution = task.get("executionInfo", {})
            if state == "completed" and execution.get("result") == "success" and execution.get("exitCode") == 0:
                return BatchStatus("succeeded")
            reason = job.get("executionInfo", {}).get("terminateReason", "")
            return BatchStatus("cancelled" if reason == CANCEL_REASON else "failed", reason)
        return BatchStatus({"active": "queued", "preparing": "queued", "running": "running"}.get(state, "unknown"))

    def cancel(self, destination, provider_id, *, request_id=None):
        self._request(destination, "POST", f"/jobs/{provider_id}/terminate", body={"terminateReason": CANCEL_REASON})


class GoogleBatchAdapter(BatchAdapter):
    provider = "gcp"

    def __init__(self, batch: JsonClient, compute: JsonClient, pools: list[GooglePool]):
        super().__init__(pools)
        self.batch, self.compute = batch, compute
        for pool in pools:
            if not pool.quota_requirements or pool.vcpus <= 0 or pool.memory_mib <= 0:
                raise ValueError("Google pool requires positive compute and regional quota metrics")
            requirements = {**pool.quota_requirements, **(pool.global_quota_requirements or {})}
            if any(not isfinite(value) or value <= 0 for value in requirements.values()):
                raise ValueError("quota requirements must be finite and positive")
            if pool.profile.backend == "gpu" and (not pool.accelerator_type or pool.accelerator_count <= 0 or not pool.global_quota_requirements):
                raise ValueError("Google GPU pool requires accelerator and global quota requirements")

    def _parent(self, pool):
        return f"projects/{pool.project}/locations/{pool.profile.region}"

    @staticmethod
    def _quota_ok(info, requirements):
        quotas = {quota["metric"]: quota["limit"] - quota["usage"] for quota in info.get("quotas", [])}
        return all(quotas.get(metric, -1) >= amount for metric, amount in requirements.items())

    def _observe(self, pool):
        region = self.compute.request("GET", f"/compute/v1/projects/{pool.project}/regions/{pool.profile.region}")
        quota = region.get("status") == "UP" and self._quota_ok(region, pool.quota_requirements)
        if pool.global_quota_requirements:
            global_info = self.compute.request("GET", f"/compute/v1/projects/{pool.project}")
            quota = quota and self._quota_ok(global_info, pool.global_quota_requirements)
        queued = 0
        params = {}
        while True:
            page = self.batch.request("GET", f"/v1/{self._parent(pool)}/jobs", params=params)
            queued += sum(1 for job in page.get("jobs", []) if job.get("status", {}).get("state") in ("QUEUED", "SCHEDULED"))
            token = page.get("nextPageToken")
            if not token:
                break
            params = {"pageToken": token}
        return CapacityObservation(_profile(pool, "queued" if quota else "unavailable", quota, queued), queued, None,
                                   "regional/global quota headroom and Batch queue; no VM reservation")

    def submit_attempt(self, job, destination, attempt_id):
        pool = self.pools[destination]
        policy = {"machineType": pool.machine_type, "provisioningModel": "STANDARD"}
        entry = {"policy": policy}
        if pool.accelerator_type:
            policy["accelerators"] = [{"type": pool.accelerator_type, "count": str(pool.accelerator_count)}]
            entry["installGpuDrivers"] = True
        body = {"priority": "90" if job.priority == "rush" else "0", "labels": {"monte-attempt": attempt_id},
                "taskGroups": [{"taskCount": "1", "parallelism": "1", "taskSpec": {
                    "runnables": [{"container": {"imageUri": pool.image, "entrypoint": "python",
                                                 "commands": ["-m", "monte_carlo_accelerator.cloud_worker"]}}],
                    "environment": {"variables": worker_environment(job, pool.profile.backend, attempt_id, mode=pool.profile.execution_mode, workers=pool.profile.cpu_workers)},
                    "computeResource": {"cpuMilli": str(pool.vcpus * 1000), "memoryMib": str(pool.memory_mib)},
                    "maxRetryCount": 0}}],
                "allocationPolicy": {"instances": [entry], "location": {"allowedLocations": [f"regions/{pool.profile.region}"]},
                                     "serviceAccount": {"email": pool.service_account}},
                "logsPolicy": {"destination": "CLOUD_LOGGING"}}
        try:
            response = self.batch.request("POST", f"/v1/{self._parent(pool)}/jobs", params={"jobId": attempt_id}, body=body)
        except ApiError as error:
            if error.status == 409:
                found = self.lookup(destination, attempt_id)
                if found:
                    return found
            if error.status in (400, 401, 403, 404, 422):
                raise SubmissionRejectedError("Google Batch rejected submission") from error
            raise
        return response["name"]

    def lookup(self, destination, attempt_id):
        pool = self.pools[destination]
        try:
            job = self.batch.request("GET", f"/v1/{self._parent(pool)}/jobs/{attempt_id}")
        except ApiError as error:
            if error.status == 404:
                return None
            raise
        if job.get("labels", {}).get("monte-attempt") != attempt_id:
            raise RuntimeError("Google Batch job correlation mismatch")
        return job["name"]

    def status(self, destination, provider_id):
        try:
            job = self.batch.request("GET", f"/v1/{provider_id}")
        except ApiError as error:
            if error.status == 404:
                return BatchStatus("missing")
            raise
        state = job.get("status", {}).get("state")
        return BatchStatus({"QUEUED": "queued", "SCHEDULED": "queued", "RUNNING": "running",
                            "SUCCEEDED": "succeeded", "FAILED": "failed", "CANCELLED": "cancelled"}.get(state, "unknown"))

    def cancel(self, destination, provider_id, *, request_id=None):
        # Use the cancel operation, retaining provider job history.
        response = self.batch.request("POST", f"/v1/{provider_id}:cancel",
                                      body={"requestId": request_id or str(uuid5(NAMESPACE_URL, provider_id + ":cancel"))})
        return response["name"]

    def cancellation_complete(self, destination, reference):
        operation = self.batch.request("GET", f"/v1/{reference}")
        if operation.get("done") and operation.get("error"):
            raise RuntimeError("Google Batch cancellation operation failed")
        return bool(operation.get("done"))
