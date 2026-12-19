import json
from threading import Thread
from types import SimpleNamespace

import pytest

from monte_carlo_accelerator.aws_service import JobApi, JobController
from monte_carlo_accelerator.cloud_artifacts import ResultInvalid, ResultPending
from monte_carlo_accelerator.cloud_batch import BatchStatus, CapacityObservation
from monte_carlo_accelerator.cloud_dispatch import JobRequest, WorkerOffer, Workload
from monte_carlo_accelerator.cloud_jobs import JobTracker


class LocalAdapter:
    provider = "aws"

    def __init__(self):
        self.offer = WorkerOffer("aws", "us-east-1", "cpu", "cpu", "ready", True, True, True, 4, 1000, .1)
        self.submissions = []
        self.state = "queued"

    def observe(self, job):
        return [CapacityObservation(self.offer, 0, 1, "local")]

    def submit_attempt(self, job, destination, attempt_id):
        self.submissions.append(attempt_id)
        return attempt_id

    def status(self, destination, provider_id):
        return BatchStatus(self.state)


class Artifacts:
    def __init__(self):
        self.state = "missing"

    def verify(self, job, attempt):
        if self.state == "missing":
            raise ResultPending("manifest missing")
        if self.state == "invalid":
            raise ResultInvalid("checksum mismatch")
        return {"job_id": job.job_id, "attempt_id": attempt.id, "result_key": "result", "result_version": "v1"}

    def download_url(self, committed):
        return "https://local.invalid/result"


def event(route, body=None, *, identity="caller-a", job_id=None, key="same-request"):
    claims = {"iss": "https://example.test", "sub": identity} if identity else {}
    return {"routeKey": route, "requestContext": {"authorizer": {"jwt": {"claims": claims}}},
            "headers": {"Idempotency-Key": key}, "body": json.dumps(body or {}),
            "pathParameters": {"job_id": job_id} if job_id else {}}


def submission(scenarios=5):
    return {"workload": {"policies": 10, "scenarios": scenarios, "years": 2}, "budget_usd": .5}


def test_api_identity_idempotency_outbox_and_result_gate(tmp_path):
    adapter, artifacts = LocalAdapter(), Artifacts()
    tracker = JobTracker(tmp_path / "jobs.db", [adapter], result_verifier=artifacts.verify)
    api = JobApi(tracker, artifacts, "us-east-1")
    assert api.handle(event("POST /jobs", submission(), identity=None))["statusCode"] == 401
    accepted = api.handle(event("POST /jobs", submission()))
    assert accepted["statusCode"] == 202
    job_id = json.loads(accepted["body"])["job_id"]
    assert api.handle(event("POST /jobs", submission())) == accepted
    assert api.handle(event("POST /jobs", submission(6)))["statusCode"] == 409
    assert api.handle(event("GET /jobs/{job_id}", job_id=job_id, identity="caller-b"))["statusCode"] == 404
    assert tracker.pending_outbox() == (job_id,)
    tracker.mark_outbox_sent(job_id)
    assert not tracker.pending_outbox()
    tracker.dispatch(tracker.get(job_id).request)
    adapter.state = "succeeded"
    assert tracker.reconcile(job_id).status == "verifying"
    assert api.handle(event("GET /jobs/{job_id}/result", job_id=job_id))["statusCode"] == 409
    artifacts.state = "valid"
    assert tracker.reconcile(job_id).status == "succeeded"
    result = api.handle(event("GET /jobs/{job_id}/result", job_id=job_id))
    assert result["statusCode"] == 200 and json.loads(result["body"])["url"] == "https://local.invalid/result"
    assert len(adapter.submissions) == 1


def test_duplicate_outbox_delivery_one_attempt_and_corrupt_result_fails(tmp_path):
    artifacts, adapter = Artifacts(), LocalAdapter()
    path = tmp_path / "jobs.db"
    first = JobTracker(path, [adapter], result_verifier=artifacts.verify)
    second = JobTracker(path, [adapter], result_verifier=artifacts.verify)
    record = first.register_submission("owner", "key", JobRequest("placeholder", Workload(10, 5, 2)))
    threads = [Thread(target=t.dispatch, args=(record.request,)) for t in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(adapter.submissions) == 1
    adapter.state = "succeeded"
    artifacts.state = "invalid"
    result = second.reconcile(record.request.job_id)
    assert result.status == "failed" and result.verified_result is None
    assert "checksum mismatch" in result.attempts[0].detail


def test_missing_manifest_times_out_without_success(tmp_path):
    now = [100.0]
    adapter, artifacts = LocalAdapter(), Artifacts()
    tracker = JobTracker(tmp_path / "jobs.db", [adapter], clock=lambda: now[0], result_verifier=artifacts.verify, result_grace_seconds=5)
    job = JobRequest("job", Workload(10, 5, 2))
    tracker.dispatch(job)
    adapter.state = "succeeded"
    assert tracker.reconcile("job").status == "verifying"
    now[0] += 6
    assert tracker.reconcile("job").status == "failed"


def test_hosted_api_limits_provider_and_controller_refuses_non_aws(tmp_path):
    adapter, artifacts = LocalAdapter(), Artifacts()
    tracker = JobTracker(tmp_path / "jobs.db", [adapter], result_verifier=artifacts.verify)
    api = JobApi(tracker, artifacts, "us-east-1")
    assert api.handle(event("POST /jobs", {**submission(), "allowed_locations": [["azure", "region"]]}))["statusCode"] == 400
    assert api.handle(event("POST /jobs", {"budget_usd": 1}))["statusCode"] == 400
    with pytest.raises(ValueError, match="only the AWS"):
        JobController(SimpleNamespace(adapters={"aws": adapter, "gcp": object()}, result_verifier=artifacts.verify), object(), "d", "r")


@pytest.mark.parametrize("overrides", [
    {"budget_usd": True},
    {"assumptions": {"projection_years": 2, "seed": "bad"}},
    {"assumptions": {"projection_years": 2.0}},
    {"assumptions": {"projection_years": 2, "policy_chunk_size": 1.5}},
])
def test_bad_hosted_inputs_are_rejected_before_dispatch(tmp_path, overrides):
    adapter, artifacts = LocalAdapter(), Artifacts()
    tracker = JobTracker(tmp_path / "jobs.db", [adapter], result_verifier=artifacts.verify)
    api = JobApi(tracker, artifacts, "us-east-1")
    assert api.handle(event("POST /jobs", {**submission(), **overrides}))["statusCode"] == 400
    assert tracker.list_jobs() == ()


def test_durable_poll_recovers_lost_dispatch_and_queue_outage(tmp_path):
    adapter, artifacts = LocalAdapter(), Artifacts()
    tracker = JobTracker(tmp_path / "jobs.db", [adapter], result_verifier=artifacts.verify)
    job = tracker.register_submission("owner", "once", JobRequest("placeholder", Workload(10, 5, 2)))
    tracker.mark_outbox_sent(job.request.job_id)

    class OfflineQueues:
        def receive_message(self, **kwargs):
            raise OSError("queue temporarily offline")

    controller = JobController(tracker, OfflineQueues(), "d", "r")
    controller.tick()
    assert len(adapter.submissions) == 1
    adapter.state, artifacts.state = "succeeded", "valid"
    controller.tick()
    assert tracker.get(job.request.job_id).status == "succeeded"


def test_open_job_deadline_expires(tmp_path):
    now = [100.0]
    adapter, artifacts = LocalAdapter(), Artifacts()
    tracker = JobTracker(tmp_path / "jobs.db", [adapter], result_verifier=artifacts.verify, clock=lambda: now[0])
    record = tracker.register_submission("owner", "key", JobRequest("placeholder", Workload(10, 5, 2), deadline_seconds=1))
    now[0] += 2
    assert tracker.expire_open(record.request.job_id)
    assert tracker.get(record.request.job_id).status == "failed"
    assert adapter.submissions == []
