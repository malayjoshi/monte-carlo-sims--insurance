from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest

from monte_carlo_accelerator.cloud_batch import (
    ApiError, AwsBatchAdapter, AwsPool, AzureBatchAdapter, AzurePool, GoogleBatchAdapter,
    GooglePool, JsonHttpClient, worker_environment,
)
from monte_carlo_accelerator.cloud_dispatch import JobRequest, SubmissionRejectedError, WorkerOffer, Workload
from monte_carlo_accelerator.models import ActuarialAssumptions


def profile(provider, backend="cpu", **kwargs):
    return replace(WorkerOffer(provider, "region", "pool", backend, "unknown", True, True,
                               True, 16, 1000, 1, queue_seconds=10), **kwargs)


def request():
    return JobRequest("job-1", Workload(4, 5, 2), priority="rush", portfolio_seed=21,
                      assumptions=ActuarialAssumptions(projection_years=2, seed=23))


class ScriptedHttp:
    def __init__(self, steps):
        self.steps = deque(steps)
        self.calls = []

    def request(self, method, path, *, params=None, body=None):
        expected_method, expected_path, response = self.steps.popleft()
        assert (method, path) == (expected_method, expected_path)
        self.calls.append((method, path, params, body))
        if isinstance(response, Exception):
            raise response
        return response

    def done(self):
        assert not self.steps


class FakeAws:
    class ClientException(Exception): pass
    exceptions = SimpleNamespace(ClientException=ClientException)

    def __init__(self):
        self.jobs = []
        self.calls = []
        self.queue_enabled = True
        self.max_vcpus = 8
        self.reject = False

    def describe_job_queues(self, **kwargs):
        assert kwargs == {"jobQueues": ["queue"]}
        return {"jobQueues": [{"state": "ENABLED" if self.queue_enabled else "DISABLED", "status": "VALID",
                               "computeEnvironmentOrder": [{"computeEnvironment": "ce"}]}]}

    def describe_compute_environments(self, **kwargs):
        assert kwargs == {"computeEnvironments": ["ce"]}
        return {"computeEnvironments": [{"state": "ENABLED", "status": "VALID", "computeResources": {"maxvCpus": self.max_vcpus}}]}

    def get_paginator(self, name):
        assert name == "list_jobs"
        return self

    def paginate(self, **kwargs):
        if "filters" in kwargs:
            yield {"jobSummaryList": [job for job in self.jobs if job["jobName"] == kwargs["filters"][0]["values"][0]]}
        else:
            yield {"jobSummaryList": [{"jobId": "queued"}] if kwargs["jobStatus"] == "RUNNABLE" else []}

    def submit_job(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject:
            raise self.ClientException("denied")
        self.jobs.append({"jobName": kwargs["jobName"], "jobId": "provider-id", "status": "SUBMITTED"})
        return {"jobId": "provider-id"}

    def describe_jobs(self, **kwargs):
        return {"jobs": [job for job in self.jobs if job["jobId"] in kwargs["jobs"]]}

    def terminate_job(self, **kwargs):
        assert kwargs["jobId"] == "provider-id"
        self.jobs[0]["status"] = "FAILED"
        self.jobs[0]["statusReason"] = kwargs["reason"]


def test_aws_capacity_submission_lookup_and_cancel():
    client = FakeAws()
    pool = AwsPool(profile("aws"), "queue", "worker:1", 2)
    adapter = AwsBatchAdapter({"region": client}, [pool])
    observation = adapter.observe(request())[0]
    assert observation.offer.availability == "queued"
    assert observation.offer.queue_seconds == 40
    assert observation.queued_jobs == 1
    assert adapter.submit_attempt(request(), pool.profile.destination, "mc-attempt") == "provider-id"
    sent = client.calls[0]
    assert sent["retryStrategy"] == {"attempts": 1}
    assert sent["jobDefinition"] == "worker:1"
    assert dict((e["name"], e["value"]) for e in sent["containerOverrides"]["environment"]) == worker_environment(request(), "cpu", "mc-attempt")
    assert adapter.lookup(pool.profile.destination, "mc-attempt") == "provider-id"
    assert adapter.status(pool.profile.destination, "provider-id").state == "queued"
    adapter.cancel(pool.profile.destination, "provider-id")
    assert adapter.status(pool.profile.destination, "provider-id").state == "cancelled"
    client.max_vcpus = 1
    assert adapter.offers(request())[0].availability == "unavailable"
    client.queue_enabled = False
    assert not adapter.offers(request())[0].quota_available
    client.reject = True
    with pytest.raises(SubmissionRejectedError):
        adapter.submit_attempt(request(), pool.profile.destination, "mc-reject")


@pytest.mark.parametrize("code", ["AccessDenied", "AccessDeniedException"])
def test_aws_definitive_access_denial_is_not_an_unresolved_submission(monkeypatch, code):
    client = FakeAws()
    pool = AwsPool(profile("aws"), "queue", "worker:1", 2)
    adapter = AwsBatchAdapter({"region": client}, [pool])

    class AccessDenied(Exception):
        response = {"Error": {"Code": code}}

    def denied(**kwargs):
        raise AccessDenied("authorization failed")

    monkeypatch.setattr(client, "submit_job", denied)
    with pytest.raises(SubmissionRejectedError, match="authorization"):
        adapter.submit_attempt(request(), pool.profile.destination, "mc-denied")


def test_aws_server_failure_remains_unresolved(monkeypatch):
    client = FakeAws()
    pool = AwsPool(profile("aws"), "queue", "worker:1", 2)
    adapter = AwsBatchAdapter({"region": client}, [pool])

    class ServerError(Exception):
        response = {"Error": {"Code": "ServerException"}}

    def failed(**kwargs):
        raise ServerError("provider outcome unknown")

    monkeypatch.setattr(client, "submit_job", failed)
    with pytest.raises(ServerError):
        adapter.submit_attempt(request(), pool.profile.destination, "mc-unknown")


def test_aws_ambiguous_lookup_never_returns_duplicate():
    client = FakeAws()
    pool = AwsPool(profile("aws"), "queue", "worker:1", 2)
    adapter = AwsBatchAdapter({"region": client}, [pool])
    for _ in range(2):
        adapter.submit_attempt(request(), pool.profile.destination, "mc-duplicate")
    with pytest.raises(RuntimeError, match="multiple"):
        adapter.lookup(pool.profile.destination, "mc-duplicate")


def test_azure_capacity_uses_paginated_free_exclusive_slots_and_backlog():
    http = ScriptedHttp([
        ("GET", "/pools/pool-id", {"state": "active", "taskSlotsPerNode": 2, "targetDedicatedNodes": 2}),
        ("GET", "/pools/pool-id/nodes", {"value": [{"state": "running", "schedulingState": "enabled", "runningTaskSlotsCount": 1}],
                                          "odata.nextLink": "/next-nodes?token=x"}),
        ("GET", "/next-nodes?token=x", {"value": [{"state": "idle", "schedulingState": "enabled", "runningTaskSlotsCount": 0}]}),
        ("GET", "/jobs", {"value": [{"state": "active", "poolInfo": {"poolId": "pool-id"}}]}),
    ])
    adapter = AzureBatchAdapter({"region": http}, [AzurePool(profile("azure"), "pool-id", "image@sha256:abc")])
    observation = adapter.observe(request())[0]
    assert observation.free_slots == 1
    assert observation.offer.availability == "ready"
    assert observation.offer.queue_seconds == 10
    http.done()


def test_azure_single_create_correlation_status_and_cancel():
    http = ScriptedHttp([
        ("POST", "/jobs", {}),
        ("GET", "/jobs/mc-abc", {"metadata": [{"name": "monte-attempt", "value": "mc-abc"}]}),
        ("GET", "/jobs/mc-abc", {"state": "active"}),
        ("GET", "/jobs/mc-abc/tasks/projection", {"state": "running"}),
        ("POST", "/jobs/mc-abc/terminate", {}),
        ("GET", "/jobs/mc-abc", {"state": "completed"}),
        ("GET", "/jobs/mc-abc/tasks/projection", {"state": "completed", "executionInfo": {"result": "failure", "exitCode": 1}}),
        ("GET", "/jobs/mc-abc", {"state": "completed"}),
        ("GET", "/jobs/mc-abc/tasks/projection", {"state": "completed", "executionInfo": {"result": "success", "exitCode": 0}}),
    ])
    pool = AzurePool(profile("azure"), "pool-id", "image@sha256:abc")
    adapter = AzureBatchAdapter({"region": http}, [pool])
    dest = pool.profile.destination
    assert adapter.submit_attempt(request(), dest, "mc-abc") == "mc-abc"
    body = http.calls[0][3]
    assert body["priority"] == 100 and body["poolInfo"] == {"poolId": "pool-id"}
    assert body["jobManagerTask"]["killJobOnCompletion"] is True
    assert body["jobManagerTask"]["constraints"] == {"maxTaskRetryCount": 0}
    assert adapter.lookup(dest, "mc-abc") == "mc-abc"
    assert adapter.status(dest, "mc-abc").state == "running"
    adapter.cancel(dest, "mc-abc")
    assert adapter.status(dest, "mc-abc").state == "failed"
    assert adapter.status(dest, "mc-abc").state == "succeeded"
    http.done()


def google_pool(backend="cpu"):
    return GooglePool(profile("gcp", backend), "project", "image@sha256:abc", "n1-standard-4", 4, 8192,
                      {"CPUS": 4, **({"NVIDIA_T4_GPUS": 1} if backend == "gpu" else {})}, "worker@example.test",
                      "nvidia-tesla-t4" if backend == "gpu" else None, int(backend == "gpu"),
                      global_quota_requirements={"GPUS_ALL_REGIONS": 1} if backend == "gpu" else None)


def test_google_capacity_uses_region_project_quotas_and_queue_pagination():
    compute = ScriptedHttp([
        ("GET", "/compute/v1/projects/project/regions/region", {"status": "UP", "quotas": [
            {"metric": "CPUS", "limit": 10, "usage": 2}, {"metric": "NVIDIA_T4_GPUS", "limit": 2, "usage": 1}]}),
        ("GET", "/compute/v1/projects/project", {"quotas": [{"metric": "GPUS_ALL_REGIONS", "limit": 1, "usage": 0}]}),
    ])
    parent = "/v1/projects/project/locations/region/jobs"
    batch = ScriptedHttp([
        ("GET", parent, {"jobs": [{"status": {"state": "QUEUED"}}], "nextPageToken": "next"}),
        ("GET", parent, {"jobs": [{"status": {"state": "SCHEDULED"}}, {"status": {"state": "RUNNING"}}]}),
    ])
    adapter = GoogleBatchAdapter(batch, compute, [google_pool("gpu")])
    observation = adapter.observe(request())[0]
    assert observation.offer.quota_available and observation.queued_jobs == 2
    assert observation.offer.queue_seconds == 70
    assert batch.calls[1][2] == {"pageToken": "next"}
    batch.done(); compute.done()


def test_google_gpu_submission_correlation_and_delete_operation():
    parent = "/v1/projects/project/locations/region/jobs"
    name = parent.removeprefix("/v1/") + "/mc-abc"
    operation = "projects/project/locations/region/operations/delete-one"
    batch = ScriptedHttp([
        ("POST", parent, {"name": name}),
        ("GET", "/v1/" + name, {"name": name, "labels": {"monte-attempt": "mc-abc"}}),
        ("GET", "/v1/" + name, {"status": {"state": "RUNNING"}}),
        ("POST", "/v1/" + name + ":cancel", {"name": operation}),
        ("GET", "/v1/" + operation, {"done": False}),
        ("GET", "/v1/" + operation, {"done": True}),
    ])
    pool = google_pool("gpu")
    adapter = GoogleBatchAdapter(batch, ScriptedHttp([]), [pool])
    dest = pool.profile.destination
    assert adapter.submit_attempt(request(), dest, "mc-abc") == name
    body = batch.calls[0][3]
    assert batch.calls[0][2] == {"jobId": "mc-abc"}
    assert body["allocationPolicy"]["instances"][0]["installGpuDrivers"] is True
    assert body["allocationPolicy"]["location"]["allowedLocations"] == ["regions/region"]
    assert body["taskGroups"][0]["taskSpec"]["maxRetryCount"] == 0
    assert adapter.lookup(dest, "mc-abc") == name
    assert adapter.status(dest, name).state == "running"
    assert adapter.cancel(dest, name) == operation
    assert not adapter.cancellation_complete(dest, operation)
    assert adapter.cancellation_complete(dest, operation)
    batch.done()


def test_missing_quota_and_discovery_failure_fail_closed():
    pool = google_pool()
    adapter = GoogleBatchAdapter(ScriptedHttp([("GET", "/v1/projects/project/locations/region/jobs", {})]),
                                 ScriptedHttp([("GET", "/compute/v1/projects/project/regions/region", {"status": "UP", "quotas": []})]), [pool])
    assert adapter.offers(request())[0].availability == "unavailable"
    adapter.compute = ScriptedHttp([("GET", "/compute/v1/projects/project/regions/region", TimeoutError())])
    assert adapter.offers(request())[0].availability == "unknown"


def test_rest_errors_classified_conservatively_and_origin_locked():
    pool = AzurePool(profile("azure"), "pool-id", "image")
    http = ScriptedHttp([("POST", "/jobs", ApiError(400)), ("POST", "/jobs", ApiError(500)),
                         ("POST", "/jobs", ApiError(409)), ("GET", "/jobs/mc-id", ApiError(404))])
    adapter = AzureBatchAdapter({"region": http}, [pool])
    with pytest.raises(SubmissionRejectedError):
        adapter.submit_attempt(request(), pool.profile.destination, "mc-id")
    for _ in range(2):
        with pytest.raises(ApiError):
            adapter.submit_attempt(request(), pool.profile.destination, "mc-id")
    http.done()
    client = JsonHttpClient("https://example.test", lambda: "test")
    with pytest.raises(ValueError, match="cross-origin"):
        client.request("GET", "https://other.test/path")


def test_aws_live_account_quota_requires_recent_usage():
    from datetime import datetime, timedelta, timezone
    quota = SimpleNamespace(get_service_quota=lambda **kwargs: {"Quota": {"Value": 8, "UsageMetric": {
        "MetricNamespace": "AWS/Usage", "MetricName": "ResourceCount", "MetricDimensions": {"Service": "EC2"},
        "MetricStatisticRecommendation": "Maximum"}}})
    points = [{"Timestamp": datetime.now(timezone.utc), "Maximum": 5}]
    monitoring = SimpleNamespace(get_metric_statistics=lambda **kwargs: {"Datapoints": points})
    pool = AwsPool(profile("aws"), "queue", "worker:1", 2, quota_code="quota-code")
    adapter = AwsBatchAdapter({"region": FakeAws()}, [pool], quota_clients={"region": quota},
                              monitoring_clients={"region": monitoring})
    assert adapter.observe(request())[0].offer.quota_available
    points[0]["Maximum"] = 7
    assert not adapter.observe(request())[0].offer.quota_available
    points[0]["Maximum"] = 0
    points[0]["Timestamp"] -= timedelta(minutes=20)
    assert not adapter.observe(request())[0].offer.quota_available
    points.clear()
    assert not adapter.observe(request())[0].offer.quota_available


def test_azure_cancelled_completed_job_with_active_task_is_terminal():
    from monte_carlo_accelerator.cloud_batch import CANCEL_REASON
    http = ScriptedHttp([
        ("GET", "/jobs/id", {"state": "terminating"}),
        ("GET", "/jobs/id", {"state": "completed", "executionInfo": {"terminateReason": CANCEL_REASON}}),
        ("GET", "/jobs/id/tasks/projection", {"state": "active"}),
    ])
    pool = AzurePool(profile("azure"), "pool-id", "image")
    adapter = AzureBatchAdapter({"region": http}, [pool])
    assert adapter.status(pool.profile.destination, "id").state == "unknown"
    assert adapter.status(pool.profile.destination, "id").state == "cancelled"
    http.done()
