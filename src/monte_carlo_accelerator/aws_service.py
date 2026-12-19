"""AWS-only authenticated job API, outbox relay, and Batch controller."""

import base64
from dataclasses import asdict, replace
from hashlib import sha256
import json
import logging
from math import isfinite
import os
from time import monotonic, sleep
from uuid import uuid4

from .cloud_artifacts import S3Artifacts, _missing
from .cloud_batch import AwsBatchAdapter, AwsPool
from .cloud_clients import aws_batch_client
from .cloud_dispatch import JobRequest, PortfolioInput, WorkerOffer, Workload
from .cloud_jobs import JobTracker
from .models import ActuarialAssumptions

logger = logging.getLogger(__name__)


class JobApi:
    """HTTP API Gateway v2 Lambda handler; trusts gateway-verified JWT claims."""

    def __init__(self, tracker: JobTracker, artifacts: S3Artifacts, region: str):
        self.tracker = tracker
        self.artifacts = artifacts
        self.region = region

    @staticmethod
    def _response(status, payload):
        return {"statusCode": status, "headers": {"content-type": "application/json", "cache-control": "no-store"},
                "body": json.dumps(payload, allow_nan=False)}

    @staticmethod
    def _owner(event):
        claims = event.get("requestContext", {}).get("authorizer", {}).get("jwt", {}).get("claims", {})
        issuer, subject = claims.get("iss"), claims.get("sub")
        if not isinstance(issuer, str) or not issuer or not isinstance(subject, str) or not subject:
            return None
        return sha256(json.dumps([issuer, subject], separators=(",", ":")).encode()).hexdigest()

    @staticmethod
    def _body(event):
        body = event.get("body") or "{}"
        if len(body) > 64 * 1024:
            raise ValueError("request body too large")
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body, validate=True)
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("request body must be an object")
        return data

    @staticmethod
    def _job_view(record):
        view = asdict(record)
        if record.request.allowed_locations is not None:
            view["request"]["allowed_locations"] = sorted(record.request.allowed_locations)
        for attempt in view["attempts"]:
            for field in ("cancel_token", "cancel_reference", "detail"):
                attempt.pop(field, None)
        if view["last_decision"] is not None:
            view["last_decision"].pop("capacity", None)
        return view

    def _submit(self, owner, event):
        headers = {key.lower(): value for key, value in (event.get("headers") or {}).items()}
        idem = headers.get("idempotency-key")
        if not isinstance(idem, str) or not 1 <= len(idem) <= 128 or not idem.strip():
            raise ValueError("a nonempty Idempotency-Key header is required")
        data = self._body(event)
        allowed = {"workload", "priority", "backend", "budget_usd", "deadline_seconds", "portfolio_seed", "assumptions", "portfolio_input"}
        if set(data) - allowed:
            raise ValueError("unsupported job fields")
        if "workload" not in data:
            raise ValueError("workload is required")
        workload = Workload(**data.pop("workload"))
        if workload.policies > 10_000_000 or workload.scenarios > 1_000_000 or workload.years > 120:
            raise ValueError("workload exceeds hosted submission limits")
        for name in ("budget_usd", "deadline_seconds"):
            value = data.get(name)
            if value is not None and (type(value) not in (int, float) or not isfinite(value)):
                raise ValueError(f"{name} must be finite numeric")
        if data.get("budget_usd") is None:
            raise ValueError("budget_usd is required")
        data.setdefault("deadline_seconds", 86400)
        if data["deadline_seconds"] is None or data["deadline_seconds"] > 86400:
            raise ValueError("hosted deadline must be no more than 86400 seconds")
        source = data.pop("portfolio_input", None)
        if source is not None:
            source = PortfolioInput(**source)
            if not source.key.startswith(f"inputs/{owner}/"):
                raise KeyError("portfolio")
            self.artifacts.validate_input(source)
            workload = replace(workload, input_gb=source.byte_length / 1e9)
        assumptions = data.pop("assumptions", None)
        assumptions = ActuarialAssumptions(**assumptions) if assumptions is not None else None
        if assumptions is not None:
            for name, value in asdict(assumptions).items():
                if name in ("projection_years", "seed", "policy_chunk_size", "scenario_chunk_size"):
                    if type(value) is not int or not 0 <= value <= 2**32 - 1:
                        raise ValueError(f"{name} must be a bounded integer")
                elif type(value) not in (int, float) or not isfinite(value):
                    raise ValueError(f"{name} must be finite numeric")
            if assumptions.policy_chunk_size * assumptions.scenario_chunk_size > 2_000_000:
                raise ValueError("chunk sizes exceed hosted memory limits")
        if data.get("portfolio_seed", 17) > 2**32 - 1:
            raise ValueError("portfolio_seed exceeds hosted limits")
        job = JobRequest("pending", workload, allowed_locations=frozenset({("aws", self.region)}),
                         portfolio_input=source, assumptions=assumptions, **data)
        try:
            record = self.tracker.register_submission(owner, idem, job)
        except ValueError as error:
            return self._response(409, {"error": str(error)})
        return self._response(202, {"job_id": record.request.job_id, "status": record.status})

    def _upload(self, owner, event):
        data = self._body(event)
        if set(data) != {"byte_length", "sha256"}:
            raise ValueError("byte_length and sha256 are required")
        key = f"inputs/{owner}/{uuid4().hex}.csv"
        source = PortfolioInput(key, "upload-pending", data["sha256"], data["byte_length"])
        return self._response(201, self.artifacts.upload_url(key, source.byte_length, source.sha256))

    def handle(self, event):
        owner = self._owner(event)
        if owner is None:
            return self._response(401, {"error": "authenticated identity required"})
        route = event.get("routeKey")
        try:
            if route == "POST /jobs":
                return self._submit(owner, event)
            if route == "POST /inputs":
                return self._upload(owner, event)
            if route not in {"GET /jobs/{job_id}", "GET /jobs/{job_id}/result", "POST /jobs/{job_id}/cancel"}:
                return self._response(404, {"error": "route not found"})
            job_id = event.get("pathParameters", {}).get("job_id", "")
            record = self.tracker.get_owned(job_id, owner)
            if route == "POST /jobs/{job_id}/cancel":
                record = self.tracker.request_cancel(job_id)
                return self._response(202, {"job_id": job_id, "status": record.status})
            if route == "GET /jobs/{job_id}/result":
                if record.status != "succeeded" or record.verified_result is None:
                    return self._response(409, {"error": "verified result unavailable", "status": record.status})
                return self._response(200, {"result": record.verified_result,
                                            "url": self.artifacts.download_url(record.verified_result)})
            return self._response(200, self._job_view(record))
        except KeyError:
            return self._response(404, {"error": "job or input not found"})
        except (TypeError, ValueError, OverflowError) as error:
            return self._response(400, {"error": str(error)})
        except Exception as error:
            if _missing(error):
                return self._response(404, {"error": "job or input not found"})
            logger.error("job API failed: %s", type(error).__name__)
            return self._response(500, {"error": "job service error"})


class JobController:
    """At-least-once dispatch, provider reconciliation and crash recovery."""

    def __init__(self, tracker: JobTracker, sqs, dispatch_queue: str, reconcile_queue: str):
        if set(tracker.adapters) != {"aws"}:
            raise ValueError("hosted dispatcher accepts only the AWS adapter")
        if tracker.result_verifier is None:
            raise ValueError("hosted dispatcher requires a result verifier")
        self.tracker = tracker
        self.sqs = sqs
        self.dispatch_queue = dispatch_queue
        self.reconcile_queue = reconcile_queue

    def relay_outbox(self) -> int:
        sent = 0
        for job_id in self.tracker.pending_outbox():
            self.sqs.send_message(QueueUrl=self.dispatch_queue, MessageBody=json.dumps({"job_id": job_id}))
            self.tracker.mark_outbox_sent(job_id)
            sent += 1
        return sent

    def _dispatch(self, body):
        record = self.tracker.get(body["job_id"])
        self.tracker.dispatch(record.request)

    def _reconcile_event(self, body):
        if body.get("source") != "aws.batch":
            raise ValueError("unrecognized provider event")
        provider_id = body["detail"]["jobId"]
        job_id = self.tracker.active_job_for_provider(provider_id)
        if job_id:
            self.tracker.reconcile(job_id)

    def _drain(self, queue, handler, wait_seconds):
        messages = self.sqs.receive_message(QueueUrl=queue, MaxNumberOfMessages=10, WaitTimeSeconds=wait_seconds).get("Messages", [])
        for message in messages:
            try:
                handler(json.loads(message["Body"]))
            except Exception as error:
                # Keep the message for visibility-timeout retry or redrive; the durable claim prevents duplicate submissions.
                logger.warning("queue processing failed: %s", type(error).__name__)
                continue
            self.sqs.delete_message(QueueUrl=queue, ReceiptHandle=message["ReceiptHandle"])
        return len(messages)

    def tick(self, *, wait_seconds=0, poll=True) -> None:
        for phase in (self.relay_outbox,
                      lambda: self._drain(self.dispatch_queue, self._dispatch, wait_seconds),
                      lambda: self._drain(self.reconcile_queue, self._reconcile_event, 0)):
            try:
                phase()
            except Exception as error:
                logger.warning("queue phase failed: %s", type(error).__name__)
        if poll:
            records = self.tracker.list_jobs(("submitting", "submitted", "running", "verifying", "cancel_requested", "waiting", "pending"))
            for record in records:
                try:
                    if record.status in {"waiting", "pending"}:
                        # Re-evaluate availability without silently repeating a confirmed rejected destination.
                        if not self.tracker.expire_open(record.request.job_id):
                            self.tracker.dispatch(record.request)
                    else:
                        self.tracker.reconcile(record.request.job_id)
                except Exception as error:
                    logger.warning("job reconciliation failed: %s", type(error).__name__)


def _database_factory(session, environment):
    import psycopg

    secrets = session.client("secretsmanager")
    def connect():
        secret = json.loads(secrets.get_secret_value(SecretId=environment["DB_SECRET_ARN"])["SecretString"])
        return psycopg.connect(host=environment["DB_HOST"], port=int(environment.get("DB_PORT", "5432")),
                               dbname=environment["DB_NAME"], user=secret["username"], password=secret["password"],
                               sslmode="verify-full", sslrootcert=environment["DB_CA_PATH"], connect_timeout=10)
    return connect


def _runtime(*, controller: bool):
    import boto3
    from botocore.config import Config
    environment = os.environ
    region = environment["AWS_REGION"]
    session = boto3.Session(region_name=region)
    artifacts = S3Artifacts(session.client("s3", config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"})), environment["MONTE_ARTIFACT_BUCKET"])
    adapters = []
    if controller:
        profiles = json.loads(environment["AWS_POOLS_JSON"])
        pools = []
        for configuration in profiles:
            profile = WorkerOffer(provider="aws", region=region, **configuration["profile"])
            pools.append(AwsPool(profile, configuration["queue"], configuration["job_definition"], configuration["vcpus"],
                                 quota_code=configuration.get("quota_code"), share_identifier=configuration.get("share_identifier")))
        quota = {region: session.client("service-quotas")} if any(pool.quota_code for pool in pools) else {}
        monitoring = {region: session.client("cloudwatch")} if quota else {}
        adapters.append(AwsBatchAdapter({region: aws_batch_client(region, session=session)}, pools,
                                        quota_clients=quota, monitoring_clients=monitoring))
    tracker = JobTracker(None, adapters, connection_factory=_database_factory(session, environment),
                         result_verifier=artifacts.verify if controller else None)
    if controller:
        return JobController(tracker, session.client("sqs"), environment["DISPATCH_QUEUE_URL"], environment["RECONCILE_QUEUE_URL"])
    return JobApi(tracker, artifacts, region)


_api = None


def lambda_handler(event, context):
    global _api
    if _api is None:
        _api = _runtime(controller=False)
    return _api.handle(event)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    controller = _runtime(controller=True)
    next_poll = 0.0
    while True:
        poll = monotonic() >= next_poll
        try:
            controller.tick(wait_seconds=10, poll=poll)
            if poll:
                next_poll = monotonic() + 30
        except Exception as error:
            logger.error("controller loop failed: %s", type(error).__name__)
            sleep(2)


if __name__ == "__main__":
    main()
