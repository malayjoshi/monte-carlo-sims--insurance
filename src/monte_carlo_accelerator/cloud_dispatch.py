"""Deterministic routing and safe submission for cloud projection jobs.

Provider adapters supply job-specific observations. This module neither queries
cloud APIs nor provisions infrastructure on import or when planning a job.
"""

from dataclasses import dataclass
from math import isfinite
import re
from time import monotonic
from typing import Iterable, Literal, Protocol

from .models import ActuarialAssumptions

Provider = Literal["aws", "azure", "gcp"]
Backend = Literal["cpu", "gpu"]
Availability = Literal["ready", "queued", "unavailable", "unknown"]
Priority = Literal["standard", "rush"]
Destination = tuple[Provider, str, str]


def _nonnegative(name: str, value: float) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class Workload:
    policies: int
    scenarios: int
    years: int
    input_gb: float = 0.0
    output_gb: float = 0.0
    required_memory_gb: float = 0.0

    def __post_init__(self) -> None:
        for name in ("policies", "scenarios", "years"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("input_gb", "output_gb", "required_memory_gb"):
            _nonnegative(name, getattr(self, name))

    @property
    def work_units(self) -> int:
        return self.policies * self.scenarios * self.years


@dataclass(frozen=True)
class PortfolioInput:
    key: str
    version_id: str
    sha256: str
    byte_length: int

    def __post_init__(self) -> None:
        if not re.fullmatch(r"inputs/[0-9a-f]{64}/[0-9a-f]{32}\.csv", self.key):
            raise ValueError("invalid portfolio object key")
        if not self.version_id or self.version_id == "null":
            raise ValueError("an immutable portfolio object version is required")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("invalid portfolio SHA-256")
        if type(self.byte_length) is not int or self.byte_length <= 0:
            raise ValueError("invalid portfolio byte length")


@dataclass(frozen=True)
class JobRequest:
    job_id: str
    workload: Workload
    priority: Priority = "standard"
    backend: Literal["auto", "cpu", "gpu"] = "auto"
    budget_usd: float | None = None
    deadline_seconds: float | None = None
    allowed_locations: frozenset[tuple[Provider, str]] | None = None
    portfolio_seed: int = 17
    assumptions: ActuarialAssumptions | None = None
    portfolio_input: PortfolioInput | None = None

    def __post_init__(self) -> None:
        if type(self.portfolio_seed) is not int or self.portfolio_seed < 0:
            raise ValueError("portfolio_seed must be a nonnegative integer")
        if self.assumptions is not None and self.assumptions.projection_years != self.workload.years:
            raise ValueError("assumptions projection years must match workload")
        if not self.job_id:
            raise ValueError("job_id is required")
        if self.priority not in ("standard", "rush"):
            raise ValueError("invalid priority")
        if self.backend not in ("auto", "cpu", "gpu"):
            raise ValueError("invalid backend")
        for name in ("budget_usd", "deadline_seconds"):
            value = getattr(self, name)
            if value is not None:
                _nonnegative(name, value)


@dataclass(frozen=True)
class WorkerOffer:
    """A provider's snapshot for one worker pool and this job's input locality.

    Throughput is policy-scenario-years per second. CPU and GPU memory limits
    describe usable memory for the selected execution mode. All prices are USD.
    Transfer rates are effective per GB for the job's input and output paths.
    """

    provider: Provider
    region: str
    pool: str
    backend: Backend
    availability: Availability
    quota_available: bool
    authorized: bool
    compatible: bool
    memory_gb: float
    work_units_per_second: float
    hourly_usd: float
    queue_seconds: float = 0.0
    startup_seconds: float = 0.0
    compute_overhead_seconds: float = 0.0
    transfer_seconds: float = 0.0
    input_usd_per_gb: float = 0.0
    output_usd_per_gb: float = 0.0
    other_usd: float = 0.0
    minimum_billable_seconds: float = 0.0
    execution_mode: Literal["single_cpu", "multicore_cpu", "fixed_gpu", "adaptive_gpu"] | None = None
    cpu_workers: int = 1

    def __post_init__(self) -> None:
        if self.provider not in ("aws", "azure", "gcp") or not self.region or not self.pool:
            raise ValueError("valid provider, region and pool are required")
        if self.backend not in ("cpu", "gpu"):
            raise ValueError("invalid backend")
        modes = ("single_cpu", "multicore_cpu") if self.backend == "cpu" else ("fixed_gpu", "adaptive_gpu")
        if self.execution_mode is not None and self.execution_mode not in modes:
            raise ValueError("execution mode is incompatible with backend")
        if type(self.cpu_workers) is not int or self.cpu_workers <= 0:
            raise ValueError("cpu_workers must be a positive integer")
        if self.cpu_workers > 1 and (self.backend != "cpu" or self.execution_mode == "single_cpu"):
            raise ValueError("multiple CPU workers require the multicore CPU backend")
        if self.availability not in ("ready", "queued", "unavailable", "unknown"):
            raise ValueError("invalid availability")
        for name in (
            "memory_gb", "work_units_per_second", "hourly_usd", "queue_seconds",
            "startup_seconds", "compute_overhead_seconds", "transfer_seconds",
            "input_usd_per_gb", "output_usd_per_gb", "other_usd", "minimum_billable_seconds",
        ):
            _nonnegative(name, getattr(self, name))
        if self.work_units_per_second == 0:
            raise ValueError("work_units_per_second must be positive")

    @property
    def destination(self) -> Destination:
        return self.provider, self.region, self.pool


@dataclass(frozen=True)
class Evaluation:
    offer: WorkerOffer
    runtime_seconds: float
    completion_seconds: float
    total_cost_usd: float
    rejection_reasons: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        return not self.rejection_reasons


@dataclass(frozen=True)
class Decision:
    ranked: tuple[Evaluation, ...]
    rejected: tuple[Evaluation, ...]
    explanation: str
    discovery_failures: tuple[str, ...] = ()

    @property
    def selected(self) -> Evaluation | None:
        return self.ranked[0] if self.ranked else None


def _evaluate(job: JobRequest, offer: WorkerOffer, excluded: frozenset[Destination]) -> Evaluation:
    workload = job.workload
    runtime = offer.compute_overhead_seconds + workload.work_units / offer.work_units_per_second
    completion = offer.queue_seconds + offer.startup_seconds + runtime + offer.transfer_seconds
    billable = max(offer.minimum_billable_seconds, offer.startup_seconds + runtime)
    cost = (billable / 3600 * offer.hourly_usd
            + workload.input_gb * offer.input_usd_per_gb
            + workload.output_gb * offer.output_usd_per_gb + offer.other_usd)
    _nonnegative("estimated completion", completion)
    _nonnegative("estimated cost", cost)

    reasons = []
    if job.portfolio_input is not None and offer.provider != "aws":
        reasons.append("external portfolio requires AWS worker")
    if offer.destination in excluded:
        reasons.append("destination excluded")
    if job.allowed_locations is not None and (offer.provider, offer.region) not in job.allowed_locations:
        reasons.append("location prohibited")
    if not offer.authorized:
        reasons.append("processing not authorized")
    if not offer.compatible:
        reasons.append("incompatible worker")
    if not offer.quota_available:
        reasons.append("quota unavailable")
    if offer.availability not in ("ready", "queued"):
        reasons.append(f"capacity {offer.availability}")
    if job.backend != "auto" and job.backend != offer.backend:
        reasons.append("backend requirement not met")
    if offer.memory_gb < workload.required_memory_gb:
        reasons.append("insufficient memory")
    if job.budget_usd is not None and cost > job.budget_usd:
        reasons.append("budget exceeded")
    if job.deadline_seconds is not None and completion > job.deadline_seconds:
        reasons.append("deadline exceeded")
    return Evaluation(offer, runtime, completion, cost, tuple(reasons))


def plan_dispatch(job: JobRequest, offers: Iterable[WorkerOffer], *,
                  excluded: frozenset[Destination] = frozenset()) -> Decision:
    """Rank eligible destinations by Standard cost or Rush completion time.

    Secondary criteria are completion time or cost, then ready availability,
    then the unique destination identifier. An empty result means no eligible
    route. Exclusions support replanning once a previous attempt is resolved.
    """
    evaluations = []
    seen = set()
    for offer in offers:
        if offer.destination in seen:
            raise ValueError(f"duplicate destination: {offer.destination}")
        seen.add(offer.destination)
        evaluations.append(_evaluate(job, offer, excluded))

    def score(item: Evaluation) -> tuple:
        cost_time = (item.total_cost_usd, item.completion_seconds)
        objective = cost_time if job.priority == "standard" else cost_time[::-1]
        return (*objective, item.offer.availability != "ready", item.offer.destination)

    ranked = tuple(sorted((item for item in evaluations if item.eligible), key=score))
    rejected = tuple(sorted((item for item in evaluations if not item.eligible),
                            key=lambda item: item.offer.destination))
    if ranked:
        winner = ranked[0]
        objective = "lowest estimated total cost" if job.priority == "standard" else "earliest estimated completion"
        explanation = (f"Selected {'/'.join(winner.offer.destination)} ({winner.offer.backend}) for {objective}: "
                       f"${winner.total_cost_usd:.6f}, {winner.completion_seconds:.1f}s including "
                       f"{winner.offer.queue_seconds:.1f}s queue; {len(rejected)} rejected.")
    else:
        explanation = "No eligible destination; inspect rejection reasons or refresh provider observations."
    return Decision(ranked, rejected, explanation)


class ProviderUnavailableError(RuntimeError):
    """Provider could not supply observations; other providers may be queried."""


class SubmissionRejectedError(RuntimeError):
    """Adapter confirms no job was created and no chargeable attempt began."""


class ProviderAdapter(Protocol):
    provider: Provider

    def offers(self, job: JobRequest) -> Iterable[WorkerOffer]: ...

    def submit(self, job: JobRequest, offer: WorkerOffer) -> str:
        """Submit the existing job manifest by job_id and return its provider ID.

        Raise SubmissionRejectedError only for a confirmed non-submission.
        Ambiguous failures must propagate for reconciliation before retrying.
        """
        ...


@dataclass(frozen=True)
class DispatchResult:
    decision: Decision
    destination: Destination | None
    provider_job_id: str | None
    submission_failures: tuple[tuple[Destination, str], ...]
    deadline_skips: tuple[Destination, ...] = ()

    @property
    def explanation(self) -> str:
        if self.destination is None:
            if not self.decision.ranked:
                return self.decision.explanation
            return "No eligible submission succeeded; inspect confirmed rejections and deadline skips."
        if self.destination == self.decision.selected.offer.destination:
            return self.decision.explanation
        return (f"Submitted {'/'.join(self.destination)} after higher-ranked destinations "
                "were rejected or exceeded the remaining deadline.")


def dispatch_job(job: JobRequest, adapters: Iterable[ProviderAdapter]) -> DispatchResult:
    """Collect observations and try ranked offers until one accepts the job.

    Fallback is allowed only following a confirmed rejection. Adapters own
    idempotency and reconciliation for ambiguous submissions; those errors
    deliberately propagate so a second cloud cannot receive the same job.
    """
    started = monotonic()
    by_provider = {}
    for adapter in adapters:
        if adapter.provider in by_provider:
            raise ValueError(f"duplicate adapter: {adapter.provider}")
        by_provider[adapter.provider] = adapter

    offers = []
    discovery_failures = []
    for provider, adapter in sorted(by_provider.items()):
        try:
            observed = tuple(adapter.offers(job))
        except ProviderUnavailableError as error:
            discovery_failures.append(f"{provider}: {error}")
            continue
        if any(offer.provider != provider for offer in observed):
            raise ValueError(f"adapter {provider} returned another provider's offer")
        offers.extend(observed)

    plan = plan_dispatch(job, offers)
    decision = Decision(plan.ranked, plan.rejected, plan.explanation, tuple(discovery_failures))
    failures = []
    deadline_skips = []
    for item in decision.ranked:
        offer = item.offer
        if (job.deadline_seconds is not None
                and item.completion_seconds > job.deadline_seconds - (monotonic() - started)):
            deadline_skips.append(offer.destination)
            continue
        try:
            provider_job_id = by_provider[offer.provider].submit(job, offer)
        except SubmissionRejectedError as error:
            failures.append((offer.destination, str(error)))
            continue
        if not provider_job_id:
            raise RuntimeError("submission returned no provider job ID; reconcile before retrying")
        return DispatchResult(decision, offer.destination, provider_job_id, tuple(failures), tuple(deadline_skips))
    return DispatchResult(decision, None, None, tuple(failures), tuple(deadline_skips))
