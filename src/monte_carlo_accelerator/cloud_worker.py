"""Container entry point for a seeded, reproducible term-life projection."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .actuarial_engine import project_term_life
from .actuarial_gpu_engine import project_term_life_gpu
from .actuarial_multicore import project_term_life_multicore
from .cloud_artifacts import S3Artifacts
from .cloud_dispatch import PortfolioInput
from .models import ActuarialAssumptions
from .portfolio_io import load_term_life_portfolio
from .policy_generator import generate_term_life_portfolio


def run(environment: dict[str, str], artifacts: S3Artifacts | None = None) -> dict:
    backend = environment["MONTE_BACKEND"]
    if backend not in ("cpu", "gpu"):
        raise ValueError("worker requires an explicit CPU or GPU backend")
    mode = environment.get("MONTE_MODE", "single_cpu" if backend == "cpu" else "fixed_gpu")
    workers = int(environment.get("MONTE_CPU_WORKERS", "1"))
    modes = ("single_cpu", "multicore_cpu") if backend == "cpu" else ("fixed_gpu", "adaptive_gpu")
    if mode not in modes or workers <= 0 or (mode != "multicore_cpu" and workers != 1):
        raise ValueError("worker mode and count are incompatible with backend")
    assumptions = ActuarialAssumptions(**json.loads(environment["MONTE_ASSUMPTIONS"]))
    if assumptions.projection_years != int(environment["MONTE_YEARS"]):
        raise ValueError("workload and assumptions disagree on projection years")
    start = perf_counter()
    source = None
    if source_json := environment.get("MONTE_PORTFOLIO_INPUT"):
        if artifacts is None:
            raise ValueError("external portfolio requires artifact storage")
        source = PortfolioInput(**json.loads(source_json))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_bytes(artifacts.read_input(source))
            portfolio = load_term_life_portfolio(path)
        if len(portfolio) != int(environment["MONTE_POLICIES"]) or not np.isfinite(portfolio.sum_assured).all() or not np.isfinite(portfolio.annual_premium).all():
            raise ValueError("portfolio rows or monetary values do not match request")
    else:
        portfolio = generate_term_life_portfolio(int(environment["MONTE_POLICIES"]), int(environment["MONTE_PORTFOLIO_SEED"]))
    setup_seconds = perf_counter() - start
    start = perf_counter()
    scenarios = int(environment["MONTE_SCENARIOS"])
    adaptive = None
    if mode == "multicore_cpu":
        result = project_term_life_multicore(portfolio, scenarios, assumptions, workers=workers)
    elif mode == "adaptive_gpu":
        from .actuarial_gpu_engine import project_term_life_gpu_adaptive
        result, report = project_term_life_gpu_adaptive(portfolio, scenarios, assumptions)
        adaptive = asdict(report)
    else:
        project = project_term_life if backend == "cpu" else project_term_life_gpu
        result = project(portfolio, scenarios, assumptions)
    projection_seconds = perf_counter() - start
    components = {name: getattr(result, name) for name in ("premium_pv", "claim_pv", "expense_pv", "net_cashflow_pv")}
    return {
        "job_id": environment["MONTE_JOB_ID"], "attempt_id": environment["MONTE_ATTEMPT_ID"],
        "backend": backend, "mode": mode, "cpu_workers": workers, "adaptive_gpu": adaptive, "policies": len(portfolio), "scenarios": int(environment["MONTE_SCENARIOS"]),
        "portfolio_seed": int(environment["MONTE_PORTFOLIO_SEED"]), "portfolio_input": asdict(source) if source else None, "assumptions": asdict(assumptions),
        "setup_seconds": setup_seconds, "projection_seconds": projection_seconds,
        "means": {name: float(np.mean(values)) for name, values in components.items()},
        "checksums": {name: sha256(values.astype("<f8", copy=False).tobytes()).hexdigest() for name, values in components.items()},
    }


def main() -> int:
    artifacts = None
    if bucket := os.environ.get("MONTE_ARTIFACT_BUCKET"):
        import boto3
        artifacts = S3Artifacts(boto3.client("s3"), bucket)
    result = run(dict(os.environ), artifacts)
    if artifacts is not None:
        artifacts.publish(result)
    payload = json.dumps(result, allow_nan=False, sort_keys=True)
    if path := os.environ.get("MONTE_RESULT_PATH"):
        destination = Path(path)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(destination)
    print(payload, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
