"""Local HTTP gateway, PostgreSQL, SQS, real Docker Batch and S3 result flow."""

from dataclasses import replace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from monte_carlo_accelerator.aws_service import JobApi, JobController
from monte_carlo_accelerator.cloud_artifacts import ResultInvalid, S3Artifacts
from monte_carlo_accelerator.cloud_batch import AwsBatchAdapter, AwsPool, worker_environment
from monte_carlo_accelerator.cloud_dispatch import WorkerOffer
from monte_carlo_accelerator.cloud_jobs import JobTracker
from monte_carlo_accelerator.cloud_worker import run


@pytest.mark.skipif(not (os.getenv("MONTE_HOSTED_TEST_IMAGE") and os.getenv("MONTE_LOCAL_POSTGRES_DSN")), reason="hosted local integration not requested")
def test_http_to_verified_s3_result(monkeypatch):
    import boto3
    import docker
    import psycopg
    from botocore.config import Config
    from moto.server import ThreadedMotoServer
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict

    image = os.environ["MONTE_HOSTED_TEST_IMAGE"]
    docker_client = docker.from_env()
    try:
        docker_client.images.get(image)
    finally:
        docker_client.close()
    dsn = os.environ["MONTE_LOCAL_POSTGRES_DSN"]
    assert conninfo_to_dict(dsn).get("host") == "127.0.0.1", "local PostgreSQL is required"
    schema = "monte_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    def connect():
        return psycopg.connect(dsn, options=f"-c search_path={schema}")
    monkeypatch.setenv("MOTO_DOCKER_NETWORK_MODE", "host")
    monkeypatch.delenv("MOTO_DOCKER_NETWORK_NAME", raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    moto = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    moto.start()
    gateway = None
    try:
        _, port = moto.get_host_and_port()
        endpoint = f"http://127.0.0.1:{port}"
        session = boto3.Session(aws_access_key_id="testing", aws_secret_access_key="testing", region_name="us-east-1")
        def client(service):
            return session.client(service, endpoint_url=endpoint, config=Config(retries={"total_max_attempts": 1}, signature_version="s3v4" if service == "s3" else "v4"))
        assert client("sts").get_caller_identity()["Account"] == "123456789012"
        ec2, iam, batch, s3, sqs = (client(name) for name in ("ec2", "iam", "batch", "s3", "sqs"))
        bucket = "monte-artifacts-local"
        s3.create_bucket(Bucket=bucket)
        s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
        dispatch = sqs.create_queue(QueueName="monte-dispatch")["QueueUrl"]
        reconcile = sqs.create_queue(QueueName="monte-reconcile")["QueueUrl"]
        vpc = ec2.create_vpc(CidrBlock="10.61.0.0/16")["Vpc"]["VpcId"]
        subnet = ec2.create_subnet(VpcId=vpc, CidrBlock="10.61.1.0/24")["Subnet"]["SubnetId"]
        sg = ec2.create_security_group(GroupName="monte-worker", Description="local test", VpcId=vpc)["GroupId"]
        role = iam.create_role(RoleName="monte-batch-role", AssumeRolePolicyDocument=json.dumps({
            "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": ["batch.amazonaws.com", "ecs-tasks.amazonaws.com"]}, "Action": "sts:AssumeRole"}]}))["Role"]["Arn"]
        ce = batch.create_compute_environment(computeEnvironmentName="monte-worker-env", type="MANAGED", state="ENABLED", serviceRole=role,
            computeResources={"type": "FARGATE", "maxvCpus": 4, "subnets": [subnet], "securityGroupIds": [sg]})["computeEnvironmentArn"]
        queue = batch.create_job_queue(jobQueueName="monte-worker-queue", state="ENABLED", priority=1,
            computeEnvironmentOrder=[{"order": 1, "computeEnvironment": ce}])["jobQueueArn"]
        worker_env = {"MONTE_ARTIFACT_BUCKET": bucket, "AWS_ENDPOINT_URL": endpoint, "AWS_DEFAULT_REGION": "us-east-1",
                      "AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_EC2_METADATA_DISABLED": "true"}
        definition = batch.register_job_definition(jobDefinitionName="monte-worker-job", type="container", platformCapabilities=["FARGATE"],
            containerProperties={"image": image, "command": ["python", "-m", "monte_carlo_accelerator.cloud_worker"], "executionRoleArn": role,
                "environment": [{"name": k, "value": v} for k, v in worker_env.items()], "resourceRequirements": [{"type": "VCPU", "value": "1"},
                {"type": "MEMORY", "value": "2048"}]})["jobDefinitionArn"]
        profile = WorkerOffer("aws", "us-east-1", "cpu", "cpu", "unknown", True, True, True, 2, 1000, .1)
        adapter = AwsBatchAdapter({"us-east-1": batch}, [AwsPool(profile, queue, definition, 1)])
        artifacts = S3Artifacts(s3, bucket)
        # API and controller use independent database connections, as in the hosted architecture.
        api_tracker = JobTracker(None, [], connection_factory=connect)
        controller_tracker = JobTracker(None, [adapter], connection_factory=connect, result_verifier=artifacts.verify)
        controller = JobController(controller_tracker, sqs, dispatch, reconcile)
        api = JobApi(api_tracker, artifacts, "us-east-1")

        class LocalGateway(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_GET(self): self._handle()
            def do_POST(self): self._handle()
            def _handle(self):
                parts = self.path.strip("/").split("/")
                route = self.command + " /" + parts[0]
                if len(parts) > 1:
                    route += "/{job_id}" + ("/" + parts[2] if len(parts) > 2 else "")
                token = self.headers.get("Authorization")
                claims = {"iss": "https://local.example", "sub": token} if token in {"owner-a", "owner-b"} else {}
                result = api.handle({"routeKey": route, "requestContext": {"authorizer": {"jwt": {"claims": claims}}},
                    "headers": dict(self.headers), "body": self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode(),
                    "pathParameters": {"job_id": parts[1]} if len(parts) > 1 else {}})
                self.send_response(result["statusCode"])
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(result["body"].encode())

        gateway = ThreadingHTTPServer(("127.0.0.1", 0), LocalGateway)
        thread = Thread(target=gateway.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{gateway.server_port}"
        def call(method, path, data=None, *, owner="owner-a", key="job-one"):
            request = Request(base + path, method=method, data=json.dumps(data).encode() if data is not None else None,
                              headers={"Authorization": owner, "Idempotency-Key": key, "Content-Type": "application/json"})
            try:
                with urlopen(request, timeout=10) as response:
                    return response.status, json.load(response)
            except HTTPError as error:
                return error.code, json.load(error)

        # Upload a versioned CSV through the presigned URL, then submit the exact version.
        portfolio = b"policy_id,age_at_entry,sum_assured,annual_premium,term_years\n1,35,100000,500,10\n2,45,75000,550,8\n"
        digest = sha256(portfolio).hexdigest()
        status, upload = call("POST", "/inputs", {"byte_length": len(portfolio), "sha256": digest})
        assert status == 201
        with urlopen(Request(upload["url"], method="PUT", data=portfolio, headers=upload["headers"])) as response:
            version = response.headers["x-amz-version-id"]
        request = {"workload": {"policies": 2, "scenarios": 12, "years": 3}, "budget_usd": .5,
                   "portfolio_input": {"key": upload["key"], "version_id": version, "sha256": digest, "byte_length": len(portfolio)}}
        assert call("POST", "/jobs", request, owner="owner-b")[0] == 404
        assert call("POST", "/jobs", request, owner="unknown")[0] == 401
        status, submitted = call("POST", "/jobs", request)
        assert status == 202, submitted
        job_id = submitted["job_id"]
        assert call("POST", "/jobs", request)[1]["job_id"] == job_id
        assert call("GET", f"/jobs/{job_id}/result")[0] == 409
        assert call("GET", f"/jobs/{job_id}", owner="owner-b")[0] == 404
        assert controller.relay_outbox() == 1
        # Simulate at-least-once message delivery; only one claimed Batch attempt may be submitted.
        sqs.send_message(QueueUrl=dispatch, MessageBody=json.dumps({"job_id": job_id}))
        controller.tick()
        record = controller_tracker.get(job_id)
        assert record.active_attempt_id is not None and len(record.attempts) == 1, record
        attempt = record.attempts[0]
        sqs.send_message(QueueUrl=reconcile, MessageBody=json.dumps({"source": "aws.batch", "detail": {"jobId": attempt.provider_id}}))
        # Restart controller, then use event processing plus periodic polling to finish.
        restarted_tracker = JobTracker(None, [adapter], connection_factory=connect, result_verifier=artifacts.verify)
        restarted = JobController(restarted_tracker, sqs, dispatch, reconcile)
        deadline = monotonic() + 70
        while monotonic() < deadline:
            restarted.tick()
            record = restarted_tracker.get(job_id)
            if record.status in ("succeeded", "failed"):
                break
            sleep(.25)
        assert record.status == "succeeded", (record.status, record.attempts[0].detail)
        assert len(record.attempts) == 1 and record.verified_result
        status, downloaded = call("GET", f"/jobs/{job_id}/result")
        assert status == 200
        with urlopen(downloaded["url"], timeout=10) as response:
            payload = response.read()
        assert sha256(payload).hexdigest() == downloaded["result"]["sha256"]
        result = json.loads(payload)
        reference = run(worker_environment(record.request, "cpu", attempt.id), artifacts)
        assert result["means"] == pytest.approx(reference["means"], abs=1e-6, rel=1e-12)
        assert result["checksums"] == reference["checksums"]
        assert not restarted_tracker.pending_outbox()
        # A valid hash alone cannot authorize a result produced under the wrong contract.
        for mutation in ({"backend": "gpu"}, {"mode": "fixed_gpu"}, {"means": {**result["means"], "premium_pv": True}}):
            invalid_attempt = replace(attempt, id="mc-" + uuid4().hex)
            artifacts.publish({**result, **mutation, "attempt_id": invalid_attempt.id})
            with pytest.raises(ResultInvalid):
                artifacts.verify(record.request, invalid_attempt)
    finally:
        if gateway is not None:
            gateway.shutdown()
            gateway.server_close()
        moto.stop()
        with psycopg.connect(dsn, autocommit=True) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
