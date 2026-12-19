from dataclasses import replace
from itertools import permutations

import pytest

import monte_carlo_accelerator.cloud_dispatch as cloud_dispatch

from monte_carlo_accelerator.cloud_dispatch import (
    JobRequest, ProviderUnavailableError, SubmissionRejectedError, WorkerOffer,
    Workload, dispatch_job, plan_dispatch,
)


def offer(provider="aws", **changes):
    base = WorkerOffer(provider, "region", "pool", "cpu", "ready", True, True,
                       True, 16, 1_000, 3.60)
    return replace(base, **changes)


def job(**changes):
    return replace(JobRequest("job-1", Workload(100, 100, 10)), **changes)


def test_workload_cost_and_completion_include_all_phases():
    workload = Workload(100, 100, 10, input_gb=2, output_gb=1)
    candidate = offer(queue_seconds=40, startup_seconds=10, compute_overhead_seconds=5,
                      transfer_seconds=20, input_usd_per_gb=.10,
                      output_usd_per_gb=.05, other_usd=.03, minimum_billable_seconds=120)
    result = plan_dispatch(job(workload=workload), [candidate]).selected
    assert result.runtime_seconds == 105
    assert result.completion_seconds == 175
    assert result.total_cost_usd == pytest.approx(.40)


def test_standard_rush_and_workload_crossover():
    cpu = offer(hourly_usd=.36)
    gpu = offer("azure", backend="gpu", hourly_usd=1.80,
                work_units_per_second=10_000, startup_seconds=30)
    small = job(workload=Workload(10, 10, 10))
    assert plan_dispatch(small, [cpu, gpu]).selected.offer == cpu
    assert plan_dispatch(job(), [cpu, gpu]).selected.offer == cpu
    assert plan_dispatch(job(priority="rush"), [cpu, gpu]).selected.offer == gpu
    large = job(workload=Workload(1_000, 1_000, 10))
    assert plan_dispatch(large, [cpu, gpu]).selected.offer == gpu
    delayed_gpu = replace(gpu, queue_seconds=120, availability="queued")
    assert plan_dispatch(job(priority="rush"), [cpu, delayed_gpu]).selected.offer == cpu


def test_hard_constraints_have_individual_explanations():
    constrained = job(backend="gpu", budget_usd=.01, deadline_seconds=10,
                      workload=Workload(100, 100, 10, required_memory_gb=32),
                      allowed_locations=frozenset({("azure", "other")}))
    candidate = offer(availability="unknown", quota_available=False,
                      authorized=False, compatible=False)
    result = plan_dispatch(constrained, [candidate])
    assert result.selected is None
    assert set(result.rejected[0].rejection_reasons) == {
        "location prohibited", "processing not authorized", "incompatible worker",
        "quota unavailable", "capacity unknown", "backend requirement not met",
        "insufficient memory", "budget exceeded", "deadline exceeded",
    }
    assert "No eligible" in result.explanation


def test_inclusive_constraints_and_explicit_gpu_no_cpu_fallback():
    gpu = offer("gcp", backend="gpu", memory_gb=16)
    exact = job(backend="gpu", deadline_seconds=100, budget_usd=.1,
                workload=Workload(100, 100, 10, required_memory_gb=16),
                allowed_locations=frozenset({("gcp", "region")}))
    assert plan_dispatch(exact, [gpu, offer()]).selected.offer == gpu
    assert plan_dispatch(exact, [replace(gpu, availability="unavailable"), offer()]).selected is None


def test_deterministic_ties_and_exclusion():
    offers = [offer("gcp"), offer("azure"), offer("aws")]
    for ordering in permutations(offers):
        ranked = plan_dispatch(job(), ordering).ranked
        assert [item.offer.provider for item in ranked] == ["aws", "azure", "gcp"]
    assert plan_dispatch(job(), offers, excluded=frozenset({offers[-1].destination})).selected.offer.provider == "azure"
    with pytest.raises(ValueError, match="duplicate destination"):
        plan_dispatch(job(), [offers[0], offers[0]])


def test_queued_tie_loses_to_ready_and_transfer_cost_changes_selection():
    queued = offer(availability="queued")
    ready = offer("azure")
    assert plan_dispatch(job(), [queued, ready]).selected.offer == ready
    local = replace(queued, input_usd_per_gb=0, availability="ready")
    remote = replace(ready, hourly_usd=.36, input_usd_per_gb=.25)
    assert plan_dispatch(job(workload=Workload(100, 100, 10, input_gb=5)), [local, remote]).selected.offer == local


class FakeAdapter:
    def __init__(self, provider, candidate, calls, error=None, discovery_error=None):
        self.provider = provider
        self.candidate = candidate
        self.calls = calls
        self.error = error
        self.discovery_error = discovery_error

    def offers(self, request):
        if self.discovery_error:
            raise self.discovery_error
        return [self.candidate]

    def submit(self, request, candidate):
        self.calls.append((request.job_id, candidate.destination))
        if self.error:
            raise self.error
        return self.provider + "-job"


def test_dispatch_falls_back_once_on_confirmed_rejection_and_records_discovery():
    calls = []
    gpu = offer("aws", backend="gpu", hourly_usd=.36)
    cpu = offer("azure")
    result = dispatch_job(job(), [
        FakeAdapter("gcp", offer("gcp"), calls, discovery_error=ProviderUnavailableError("offline")),
        FakeAdapter("azure", cpu, calls),
        FakeAdapter("aws", gpu, calls, error=SubmissionRejectedError("capacity lost")),
    ])
    assert calls == [("job-1", gpu.destination), ("job-1", cpu.destination)]
    assert result.destination == cpu.destination
    assert result.provider_job_id == "azure-job"
    assert "Submitted azure/region/pool" in result.explanation
    assert result.submission_failures == ((gpu.destination, "capacity lost"),)
    assert result.decision.discovery_failures == ("gcp: offline",)


def test_ambiguous_submission_never_retries_or_falls_back():
    calls = []
    with pytest.raises(TimeoutError):
        dispatch_job(job(), [FakeAdapter("aws", offer(), calls, error=TimeoutError()),
                             FakeAdapter("azure", offer("azure"), calls)])
    assert len(calls) == 1


def test_all_rejected_and_all_exhausted_return_unassigned():
    calls = []
    adapter = FakeAdapter("aws", offer(), calls, error=SubmissionRejectedError("no slot"))
    empty = dispatch_job(job(backend="gpu"), [adapter])
    assert empty.destination is None and not calls
    exhausted = dispatch_job(job(), [adapter])
    assert exhausted.provider_job_id is None and exhausted.submission_failures
    assert len(calls) == 1


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1])
def test_invalid_numeric_inputs_rejected(invalid):
    with pytest.raises(ValueError):
        offer(hourly_usd=invalid)
    with pytest.raises(ValueError):
        job(budget_usd=invalid)
    with pytest.raises(ValueError):
        Workload(1, 1, 1, input_gb=invalid)


def test_adapter_cannot_return_other_providers_offer():
    with pytest.raises(ValueError, match="another provider"):
        dispatch_job(job(), [FakeAdapter("aws", offer("azure"), [])])


def test_fallback_rechecks_remaining_deadline(monkeypatch):
    times = iter([0, 1, 25])
    monkeypatch.setattr(cloud_dispatch, "monotonic", lambda: next(times))
    calls = []
    result = dispatch_job(job(deadline_seconds=120), [
        FakeAdapter("aws", offer(), calls, error=SubmissionRejectedError("no slot")),
        FakeAdapter("azure", offer("azure"), calls),
    ])
    assert len(calls) == 1
    assert result.destination is None
    assert result.deadline_skips == (offer("azure").destination,)
    assert "No eligible submission" in result.explanation
