from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import json
import os
import subprocess
import sys
from threading import Event

import pytest

from monte_carlo_accelerator.cloud_batch import BatchStatus, CapacityObservation, worker_environment
from monte_carlo_accelerator.cloud_dispatch import JobRequest, SubmissionRejectedError, WorkerOffer, Workload
from monte_carlo_accelerator.cloud_jobs import JobTracker
from monte_carlo_accelerator import cloud_worker
from monte_carlo_accelerator.cloud_worker import run
from monte_carlo_accelerator.models import ActuarialAssumptions


class SimBatch:
    def __init__(self, provider, *, hourly=1, backend="cpu", reject=False, timeout=False):
        self.provider = provider
        self.offer = WorkerOffer(provider, "region", "pool", backend, "ready", True, True, True, 16, 1000, hourly)
        self.jobs = {}
        self.submissions = []
        self.reject = reject
        self.timeout = timeout
        self.cancelled = []
        self.operation_done = False

    def observe(self, job):
        return [CapacityObservation(self.offer, 0, 1, "simulated")]

    def submit_attempt(self, job, dest, attempt_id):
        self.submissions.append(attempt_id)
        if self.reject:
            raise SubmissionRejectedError("capacity lost")
        self.jobs[attempt_id] = "queued"
        if self.timeout:
            raise TimeoutError("response was lost")
        return attempt_id

    def lookup(self, dest, attempt_id):
        return attempt_id if attempt_id in self.jobs else None

    def status(self, dest, provider_id):
        return BatchStatus(self.jobs.get(provider_id, "missing"))

    def cancel(self, dest, provider_id, *, request_id=None):
        self.cancelled.append(provider_id)
        if self.provider == "gcp":
            return "delete-operation"
        return None

    def cancellation_complete(self, dest, reference):
        assert reference == "delete-operation"
        return self.operation_done


def job(**kwargs):
    return replace(JobRequest("job-1", Workload(10, 10, 2)), **kwargs)


def test_durable_dispatch_fallback_and_restart(tmp_path):
    db = tmp_path / "jobs.db"
    aws, azure = SimBatch("aws", hourly=.1, reject=True), SimBatch("azure")
    tracker = JobTracker(db, [aws, azure])
    result = tracker.dispatch(job())
    assert result.status == "submitted"
    assert [item.status for item in result.attempts] == ["rejected", "submitted"]
    assert result.last_decision["capacity"][0]["detail"] == "simulated"
    assert result.last_decision["decision"]["ranked"][0]["offer"]["provider"] == "aws"
    reopened = JobTracker(db, [aws, azure])
    assert reopened.dispatch(job()).active_attempt_id == result.active_attempt_id
    assert len(aws.submissions) == len(azure.submissions) == 1
    with pytest.raises(ValueError, match="different request"):
        reopened.dispatch(job(priority="rush"))
    azure.jobs[result.active_attempt_id] = "running"
    assert reopened.reconcile("job-1").status == "running"
    azure.jobs[result.active_attempt_id] = "queued"  # stale observation cannot regress running
    assert reopened.reconcile("job-1").status == "running"
    azure.jobs[result.active_attempt_id] = "succeeded"
    assert reopened.reconcile("job-1").status == "succeeded"
    assert reopened.dispatch(job()).status == "succeeded"
    assert len(azure.submissions) == 1


def test_ambiguous_submit_retains_claim_until_positive_lookup(tmp_path):
    db = tmp_path / "jobs.db"
    aws, azure = SimBatch("aws", hourly=.1, timeout=True), SimBatch("azure")
    tracker = JobTracker(db, [aws, azure])
    with pytest.raises(TimeoutError):
        tracker.dispatch(job())
    reopened = JobTracker(db, [aws, azure])
    claim = reopened.get("job-1")
    assert claim.status == "submitting" and claim.attempts[0].provider_id is None
    assert reopened.dispatch(job()).status == "submitting"
    # A temporarily empty provider lookup is deliberately inconclusive.
    provider_state = aws.jobs.pop(claim.active_attempt_id)
    assert reopened.reconcile("job-1").status == "submitting"
    aws.jobs[claim.active_attempt_id] = provider_state
    recovered = reopened.reconcile("job-1")
    assert recovered.status == "submitted"
    assert recovered.attempts[0].provider_id == claim.active_attempt_id
    assert len(aws.submissions) == 1 and not azure.submissions


def test_concurrent_dispatch_claims_exactly_one_provider_job(tmp_path):
    started, finish = Event(), Event()

    class BlockingBatch(SimBatch):
        def submit_attempt(self, *args):
            started.set()
            assert finish.wait(5)
            return super().submit_attempt(*args)

    aws = BlockingBatch("aws")
    db = tmp_path / "jobs.db"
    first, second = JobTracker(db, [aws]), JobTracker(db, [aws])
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(first.dispatch, job())
        try:
            assert started.wait(5)
            assert second.dispatch(job()).status == "submitting"
        finally:
            finish.set()
        assert future.result().status == "submitted"
    assert len(aws.submissions) == 1


def test_cancel_and_reroute_only_after_confirmed_terminal_and_budget_check(tmp_path):
    aws, azure = SimBatch("aws", hourly=.1, backend="gpu"), SimBatch("azure")
    tracker = JobTracker(tmp_path / "jobs.db", [aws, azure])
    record = tracker.dispatch(job(budget_usd=.1))
    assert record.attempts[0].destination[0] == "aws"
    assert tracker.cancel("job-1").status == "cancel_requested"
    assert aws.cancelled == [record.active_attempt_id]
    with pytest.raises(ValueError, match="confirmed cancelled"):
        tracker.reroute_cancelled("job-1", spent_usd=0)
    aws.jobs[record.active_attempt_id] = "cancelled"
    assert tracker.reconcile("job-1").status == "cancelled"
    result = tracker.reroute_cancelled("job-1", spent_usd=.01)
    assert result.spent_usd == .01 and result.status == "submitted"
    assert result.attempts[-1].destination[0] == "azure"
    assert len(aws.submissions) == len(azure.submissions) == 1


def test_google_cancel_waits_for_operation_even_when_job_disappears(tmp_path):
    google, aws = SimBatch("gcp", hourly=.1), SimBatch("aws")
    tracker = JobTracker(tmp_path / "jobs.db", [google, aws])
    record = tracker.dispatch(job())
    assert tracker.cancel("job-1").status == "cancel_requested"
    google.jobs.pop(record.active_attempt_id)
    assert tracker.reconcile("job-1").status == "cancel_requested"
    google.operation_done = True
    google.jobs[record.active_attempt_id] = "cancelled"
    assert tracker.reconcile("job-1").status == "cancelled"
    assert tracker.reroute_cancelled("job-1", spent_usd=0).status == "submitted"
    assert len(aws.submissions) == 1


def test_deadline_from_registration_and_explicit_gpu_filter(tmp_path):
    now = [100.0]
    aws, azure = SimBatch("aws", backend="gpu"), SimBatch("azure")
    tracker = JobTracker(tmp_path / "jobs.db", [aws, azure], clock=lambda: now[0])
    request = job(backend="gpu", deadline_seconds=10)
    tracker.register(request)
    now[0] += 11
    record = tracker.dispatch(request)
    assert record.status == "waiting" and not record.attempts
    reasons = [item["rejection_reasons"] for item in record.last_decision["decision"]["rejected"]]
    assert any("deadline exceeded" in reason for reason in reasons)
    assert any("backend requirement not met" in reason for reason in reasons)


def test_cancel_pending_never_submits_and_unknown_status_does_not_requeue(tmp_path):
    aws = SimBatch("aws")
    tracker = JobTracker(tmp_path / "jobs.db", [aws])
    tracker.register(job())
    assert tracker.cancel("job-1").status == "cancelled"
    assert tracker.dispatch(job()).status == "cancelled"
    assert not aws.submissions
    other = tracker.dispatch(job(job_id="job-2"))
    aws.jobs.clear()
    assert tracker.reconcile("job-2").status == "submitted"
    assert tracker.dispatch(job(job_id="job-2")).active_attempt_id == other.active_attempt_id
    assert len(aws.submissions) == 1


def test_worker_runs_actual_cpu_projection_and_reproducible_artifact(tmp_path):
    request = job(portfolio_seed=31, assumptions=ActuarialAssumptions(projection_years=2, seed=42))
    env = worker_environment(request, "cpu", "attempt-1")
    first = run(env)
    second = run(worker_environment(request, "cpu", "attempt-2"))
    assert first["means"] == second["means"]
    assert first["checksums"] == second["checksums"]
    assert len(first["checksums"]) == 4 and first["assumptions"]["seed"] == 42
    path = tmp_path / "result.json"
    process = subprocess.run([sys.executable, "-m", "monte_carlo_accelerator.cloud_worker"], check=True,
                             capture_output=True, text=True, env={**env, "MONTE_RESULT_PATH": str(path),
                                 "PYTHONPATH": str(Path(cloud_worker.__file__).resolve().parent.parent),
                                 "PYTHONDONTWRITEBYTECODE": "1"})
    artifact = json.loads(path.read_text())
    assert artifact == json.loads(process.stdout)
    assert artifact["checksums"] == first["checksums"]


def test_confirmed_rejection_can_be_retried_explicitly(tmp_path):
    aws = SimBatch("aws", reject=True)
    tracker = JobTracker(tmp_path / "jobs.db", [aws])
    assert tracker.dispatch(job()).status == "waiting"
    aws.reject = False
    assert tracker.dispatch(job()).status == "waiting"
    assert len(aws.submissions) == 1
    result = tracker.dispatch(job(), retry_rejected=True)
    assert result.status == "submitted" and len(aws.submissions) == 2
    assert result.attempts[0].finished_at is not None and result.attempts[1].submitted_at is not None
    assert len(tracker.decision_history("job-1")) == 3
    assert tracker.list_jobs()[0].active_attempt_id == result.active_attempt_id


def test_unrelated_failure_after_cancel_does_not_authorize_reroute(tmp_path):
    aws = SimBatch("aws")
    tracker = JobTracker(tmp_path / "jobs.db", [aws])
    result = tracker.dispatch(job())
    tracker.cancel("job-1")
    aws.jobs[result.active_attempt_id] = "failed"
    assert tracker.reconcile("job-1").status == "failed"
    with pytest.raises(ValueError):
        tracker.reroute_cancelled("job-1", spent_usd=0)


def test_google_expired_cancel_operation_can_be_retried(tmp_path):
    from monte_carlo_accelerator.cloud_batch import ApiError

    class ExpiredGoogle(SimBatch):
        tokens = []
        def cancel(self, dest, provider_id, *, request_id=None):
            self.tokens.append(request_id)
            return super().cancel(dest, provider_id, request_id=request_id)
        def cancellation_complete(self, dest, reference):
            raise ApiError(404)

    google = ExpiredGoogle("gcp")
    tracker = JobTracker(tmp_path / "jobs.db", [google])
    result = tracker.dispatch(job())
    tracker.cancel("job-1")
    assert tracker.reconcile("job-1").status == "cancel_requested"
    tracker.reconcile("job-1")
    assert len(google.tokens) == 2 and google.tokens[0] != google.tokens[1]
    google.jobs[result.active_attempt_id] = "cancelled"
    assert tracker.reconcile("job-1").status == "cancelled"


def test_worker_multicore_matches_single_cpu():
    single = run(worker_environment(job(), "cpu", "one"))
    multi = run(worker_environment(job(), "cpu", "two", mode="multicore_cpu", workers=2))
    assert multi["mode"] == "multicore_cpu" and multi["cpu_workers"] == 2
    assert multi["means"] == pytest.approx(single["means"], rel=1e-12, abs=1e-6)


def test_adaptive_gpu_worker_uses_existing_engine_and_records_report(monkeypatch):
    from dataclasses import dataclass
    import monte_carlo_accelerator.actuarial_gpu_engine as gpu_engine
    from monte_carlo_accelerator.actuarial_engine import project_term_life

    @dataclass
    class Report:
        attempts: int = 2

    def fake_gpu(policies, scenarios, assumptions):
        return project_term_life(policies, scenarios, assumptions), Report()

    monkeypatch.setattr(gpu_engine, "project_term_life_gpu_adaptive", fake_gpu, raising=False)
    result = run(worker_environment(job(), "gpu", "gpu-attempt", mode="adaptive_gpu"))
    assert result["mode"] == "adaptive_gpu" and result["adaptive_gpu"] == {"attempts": 2}
    assert result["means"] == run(worker_environment(job(), "cpu", "cpu-attempt"))["means"]


def test_transient_google_cancel_operation_error_preserves_request_id(tmp_path):
    from monte_carlo_accelerator.cloud_batch import ApiError

    class TransientGoogle(SimBatch):
        def cancellation_complete(self, dest, reference):
            raise ApiError(503)

    google = TransientGoogle("gcp")
    tracker = JobTracker(tmp_path / "jobs.db", [google])
    record = tracker.dispatch(job())
    cancelled = tracker.cancel("job-1")
    with pytest.raises(ApiError):
        tracker.reconcile("job-1")
    current = tracker.get("job-1").attempts[0]
    assert current.cancel_reference == cancelled.attempts[0].cancel_reference
    assert current.cancel_token == cancelled.attempts[0].cancel_token
    google.jobs[record.active_attempt_id] = "cancelled"
    assert tracker.reconcile("job-1").status == "cancelled"
