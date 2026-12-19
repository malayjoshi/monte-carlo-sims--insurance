"""Durable, single-ledger Batch dispatch and reconciliation.

SQLite serializes claims across processes on one host. Provider calls are made
outside transactions, with the attempt recorded before submission. A crash or
ambiguous response leaves the attempt claimed until positive reconciliation.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sqlite3
from time import time
from uuid import uuid4

from .cloud_batch import ApiError, BatchAdapter
from .cloud_dispatch import JobRequest, SubmissionRejectedError, Workload, plan_dispatch
from .models import ActuarialAssumptions

_TERMINAL = {"succeeded", "failed", "cancelled"}
_OPEN = {"pending", "waiting"}


def _job_json(job: JobRequest) -> str:
    data = asdict(job)
    if job.allowed_locations is not None:
        data["allowed_locations"] = sorted(job.allowed_locations)
    return json.dumps(data, sort_keys=True, allow_nan=False)


def _restore(payload: str) -> JobRequest:
    data = json.loads(payload)
    data["workload"] = Workload(**data["workload"])
    if data["allowed_locations"] is not None:
        data["allowed_locations"] = frozenset(tuple(location) for location in data["allowed_locations"])
    if data.get("assumptions") is not None:
        data["assumptions"] = ActuarialAssumptions(**data["assumptions"])
    return JobRequest(**data)


@dataclass(frozen=True)
class Attempt:
    id: str
    destination: tuple[str, str, str]
    status: str
    provider_id: str | None
    estimated_cost_usd: float
    created_at: float
    updated_at: float
    detail: str
    cancel_sent: bool
    cancel_reference: str | None
    cancel_token: str | None
    submitted_at: float | None
    started_at: float | None
    finished_at: float | None


@dataclass(frozen=True)
class JobRecord:
    request: JobRequest
    status: str
    active_attempt_id: str | None
    attempts: tuple[Attempt, ...]
    created_at: float
    spent_usd: float
    last_decision: dict | None


class JobTracker:
    def __init__(self, database: str | Path, adapters: list[BatchAdapter], *, clock=time):
        self.database = str(database)
        if self.database == ":memory:":
            raise ValueError("job tracker requires a durable SQLite path")
        self.adapters = {adapter.provider: adapter for adapter in adapters}
        if len(self.adapters) != len(adapters):
            raise ValueError("duplicate provider adapter")
        self.clock = clock
        with self._transaction() as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute('''CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL,
                active_attempt TEXT, created REAL NOT NULL, spent REAL NOT NULL DEFAULT 0,
                decision TEXT)''')
            db.execute('''CREATE TABLE IF NOT EXISTS attempts (
                id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                destination TEXT NOT NULL, state TEXT NOT NULL, provider_id TEXT,
                estimate REAL NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
                detail TEXT NOT NULL DEFAULT '', cancel_sent INTEGER NOT NULL DEFAULT 0, cancel_reference TEXT, cancel_token TEXT,
                submitted_at REAL, started_at REAL, finished_at REAL)''')
            db.execute('CREATE INDEX IF NOT EXISTS attempts_job ON attempts(job_id)')
            db.execute("CREATE TABLE IF NOT EXISTS decisions (id INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id), observed REAL NOT NULL, payload TEXT NOT NULL)")

    @contextmanager
    def _transaction(self):
        db = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _read(self, db, job_id):
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        attempts = tuple(Attempt(entry["id"], tuple(json.loads(entry["destination"])), entry["state"],
                                 entry["provider_id"], entry["estimate"], entry["created"], entry["updated"],
                                 entry["detail"], bool(entry["cancel_sent"]), entry["cancel_reference"], entry["cancel_token"],
                                 entry["submitted_at"], entry["started_at"], entry["finished_at"])
                         for entry in db.execute("SELECT * FROM attempts WHERE job_id=? ORDER BY created, rowid", (job_id,)))
        return JobRecord(_restore(row["payload"]), row["state"], row["active_attempt"], attempts,
                         row["created"], row["spent"], json.loads(row["decision"]) if row["decision"] else None)

    def get(self, job_id: str) -> JobRecord:
        with self._transaction() as db:
            return self._read(db, job_id)

    def list_jobs(self) -> tuple[JobRecord, ...]:
        """Recover all jobs, including unresolved submissions, after a restart."""
        with self._transaction() as db:
            return tuple(self._read(db, row["id"]) for row in db.execute("SELECT id FROM jobs ORDER BY created,id"))

    def decision_history(self, job_id: str) -> tuple[dict, ...]:
        with self._transaction() as db:
            self._read(db, job_id)
            return tuple({"observed_at": row["observed"], **json.loads(row["payload"])}
                         for row in db.execute("SELECT observed,payload FROM decisions WHERE job_id=? ORDER BY id", (job_id,)))

    def register(self, job: JobRequest) -> JobRecord:
        payload = _job_json(job)
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO jobs(id,payload,state,created) VALUES(?,?,'pending',?)",
                       (job.job_id, payload, self.clock()))
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (job.job_id,)).fetchone()
            if row["payload"] != payload:
                raise ValueError("job_id already belongs to a different request")
            return self._read(db, job.job_id)

    def _remaining(self, record: JobRecord):
        request = record.request
        deadline = request.deadline_seconds
        budget = request.budget_usd
        return replace(request,
                       deadline_seconds=None if deadline is None else max(0, deadline - max(0, self.clock() - record.created_at)),
                       budget_usd=None if budget is None else max(0, budget - record.spent_usd))

    def _claim(self, job_id, item, retryable_attempt_ids):
        with self._transaction() as db:
            record = self._read(db, job_id)
            if record.status not in _OPEN or record.active_attempt_id:
                return None
            destination = item.offer.destination
            if any(attempt.destination == destination and attempt.id not in retryable_attempt_ids for attempt in record.attempts):
                return None
            request = self._remaining(record)
            if record.request.budget_usd is not None and record.spent_usd > record.request.budget_usd:
                return None
            if (request.deadline_seconds is not None and item.completion_seconds > request.deadline_seconds
                    or request.budget_usd is not None and item.total_cost_usd > request.budget_usd):
                return None
            attempt_id = "mc-" + uuid4().hex
            now = self.clock()
            db.execute("INSERT INTO attempts(id,job_id,destination,state,estimate,created,updated) VALUES(?,?,?,'submitting',?,?,?)",
                       (attempt_id, job_id, json.dumps(destination), item.total_cost_usd, now, now))
            db.execute("UPDATE jobs SET state='submitting',active_attempt=? WHERE id=?", (attempt_id, job_id))
            return attempt_id

    def _accepted(self, job_id, attempt_id, provider_id):
        if not provider_id:
            raise RuntimeError("provider returned no job identifier; reconciliation required")
        with self._transaction() as db:
            record = self._read(db, job_id)
            if record.active_attempt_id != attempt_id:
                raise RuntimeError("submission claim changed unexpectedly")
            attempt = next(item for item in record.attempts if item.id == attempt_id)
            if attempt.provider_id is not None and attempt.provider_id != provider_id:
                raise RuntimeError("provider job identifier conflict")
            if record.status not in {"submitting", "cancel_requested"}:
                return
            state = "cancel_requested" if record.status == "cancel_requested" else "submitted"
            db.execute("UPDATE attempts SET state=?,provider_id=?,updated=?,submitted_at=COALESCE(submitted_at,?) WHERE id=?",
                       (state, provider_id, self.clock(), self.clock(), attempt_id))
            db.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))

    def _rejected(self, job_id, attempt_id, detail):
        with self._transaction() as db:
            record = self._read(db, job_id)
            if record.active_attempt_id != attempt_id:
                raise RuntimeError("submission claim changed unexpectedly")
            attempt = next(item for item in record.attempts if item.id == attempt_id)
            if attempt.provider_id is not None:
                raise RuntimeError("rejected attempt already has a provider job")
            state = "cancelled" if record.status == "cancel_requested" else "waiting"
            db.execute("UPDATE attempts SET state='rejected',detail=?,updated=?,finished_at=? WHERE id=?",
                       (detail, self.clock(), self.clock(), attempt_id))
            db.execute("UPDATE jobs SET state=?,active_attempt=NULL WHERE id=?", (state, job_id))

    def dispatch(self, job: JobRequest, *, retry_rejected: bool = False) -> JobRecord:
        """Dispatch an open job. An explicit retry can reconsider confirmed rejections."""
        record = self.register(job)
        if record.status not in _OPEN:
            return record
        observations = [observation for adapter in self.adapters.values() for observation in adapter.observe(job)]
        retryable = frozenset(attempt.id for attempt in record.attempts if retry_rejected and attempt.status == "rejected")
        decision = plan_dispatch(self._remaining(record), (item.offer for item in observations),
                                 excluded=frozenset(attempt.destination for attempt in record.attempts if attempt.id not in retryable))
        payload = json.dumps({"decision": asdict(decision), "capacity": [asdict(item) for item in observations]}, allow_nan=False)
        with self._transaction() as db:
            updated = db.execute("UPDATE jobs SET decision=? WHERE id=? AND state IN ('pending','waiting')", (payload, job.job_id))
            if updated.rowcount:
                db.execute("INSERT INTO decisions(job_id,observed,payload) VALUES(?,?,?)", (job.job_id, self.clock(), payload))
        for item in decision.ranked:
            attempt_id = self._claim(job.job_id, item, retryable)
            if attempt_id is None:
                if self.get(job.job_id).status not in _OPEN:
                    break
                continue
            try:
                provider_id = self.adapters[item.offer.provider].submit_attempt(job, item.offer.destination, attempt_id)
            except SubmissionRejectedError as error:
                self._rejected(job.job_id, attempt_id, str(error))
                continue
            except Exception as error:
                # Keep an unresolved claim across crashes, timeouts and unknown provider responses.
                with self._transaction() as db:
                    db.execute("UPDATE attempts SET detail=?,updated=? WHERE id=? AND provider_id IS NULL",
                               (f"submission unresolved: {type(error).__name__}", self.clock(), attempt_id))
                raise
            self._accepted(job.job_id, attempt_id, provider_id)
            return self.get(job.job_id)
        with self._transaction() as db:
            db.execute("UPDATE jobs SET state='waiting' WHERE id=? AND state='pending'", (job.job_id,))
        return self.get(job.job_id)

    def _active(self, record):
        return next((attempt for attempt in record.attempts if attempt.id == record.active_attempt_id), None)

    def _update_status(self, job_id, attempt, provider_state, detail):
        with self._transaction() as db:
            record = self._read(db, job_id)
            if record.active_attempt_id != attempt.id or record.status in _TERMINAL:
                return record
            current = self._active(record)
            state = record.status
            if provider_state == "succeeded":
                state = "succeeded"
            elif provider_state in {"failed", "cancelled"}:
                state = provider_state
            elif record.status != "cancel_requested":
                if provider_state == "running":
                    state = "running"
                elif provider_state == "queued" and state != "running":
                    state = "submitted"
            now = self.clock()
            db.execute("UPDATE attempts SET state=?,detail=?,updated=?,started_at=COALESCE(started_at,?),finished_at=COALESCE(finished_at,?) WHERE id=?",
                       (state, detail, now, now if provider_state == "running" else None, now if state in _TERMINAL else None, attempt.id))
            db.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))
            return self._read(db, job_id)

    def reconcile(self, job_id: str) -> JobRecord:
        record = self.get(job_id)
        attempt = self._active(record)
        if attempt is None or record.status in _TERMINAL:
            return record
        adapter = self.adapters[attempt.destination[0]]
        if attempt.provider_id is None:
            provider_id = adapter.lookup(attempt.destination, attempt.id)
            if provider_id is None:
                return record  # absence is never proof that a write did not occur
            self._accepted(job_id, attempt.id, provider_id)
            record = self.get(job_id)
            if record.active_attempt_id != attempt.id or record.status in _TERMINAL:
                return record
            attempt = self._active(record)
        status = adapter.status(attempt.destination, attempt.provider_id)
        record = self._update_status(job_id, attempt, status.state, status.detail or status.state)
        if record.status != "cancel_requested" or record.active_attempt_id != attempt.id:
            return record
        attempt = self._active(record)
        if attempt.cancel_reference:
            try:
                adapter.cancellation_complete(attempt.destination, attempt.cancel_reference)
            except RuntimeError as error:
                if isinstance(error, ApiError) and error.status not in (404, 410):
                    raise  # preserve the operation and request ID across transient failures
                # The job status is authoritative even if a long-running operation
                # expired or failed. A later pass can send a new cancellation ID.
                with self._transaction() as db:
                    db.execute("UPDATE attempts SET cancel_reference=NULL,cancel_sent=0,cancel_token=?,detail=?,updated=? "
                               "WHERE id=? AND state='cancel_requested' AND cancel_reference=?",
                               (str(uuid4()), f"cancellation operation unresolved: {type(error).__name__}",
                                self.clock(), attempt.id, attempt.cancel_reference))
            return self.get(job_id)
        if not attempt.cancel_sent and status.state in {"queued", "running"}:
            reference = adapter.cancel(attempt.destination, attempt.provider_id, request_id=attempt.cancel_token)
            with self._transaction() as db:
                db.execute("UPDATE attempts SET cancel_sent=1,cancel_reference=?,updated=? WHERE id=? AND state='cancel_requested'",
                           (reference, self.clock(), attempt.id))
        return self.get(job_id)

    def cancel(self, job_id: str) -> JobRecord:
        with self._transaction() as db:
            record = self._read(db, job_id)
            if record.status in _TERMINAL:
                return record
            state = "cancel_requested" if record.active_attempt_id else "cancelled"
            db.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))
            if record.active_attempt_id:
                db.execute("UPDATE attempts SET state=?,updated=?,cancel_token=COALESCE(cancel_token,?) WHERE id=?",
                           (state, self.clock(), str(uuid4()), record.active_attempt_id))
        return self.reconcile(job_id)

    def reroute_cancelled(self, job_id: str, *, spent_usd: float) -> JobRecord:
        """Requeue a confirmed cancelled attempt with its reconciled incurred cost.

        The original deadline and budget remain in force; cancelled destinations
        remain excluded. The caller supplies actual cost incurred for this attempt.
        """
        from math import isfinite
        if not isfinite(spent_usd) or spent_usd < 0:
            raise ValueError("spent_usd must be finite and nonnegative")
        with self._transaction() as db:
            record = self._read(db, job_id)
            attempt = self._active(record)
            if record.status != "cancelled" or attempt is None or attempt.status != "cancelled":
                raise ValueError("rerouting requires a confirmed cancelled provider attempt")
            db.execute("UPDATE jobs SET state='waiting',active_attempt=NULL,spent=spent+? WHERE id=?", (spent_usd, job_id))
        return self.dispatch(record.request)
