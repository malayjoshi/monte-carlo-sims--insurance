"""Opt-in, Docker-backed AWS Batch worker integration using Moto."""

import json
import os
from time import monotonic, sleep

import pytest

from monte_carlo_accelerator.cloud_batch import AwsBatchAdapter, AwsPool, worker_environment
from monte_carlo_accelerator.cloud_dispatch import JobRequest, WorkerOffer, Workload
from monte_carlo_accelerator.cloud_jobs import JobTracker
from monte_carlo_accelerator.cloud_worker import run


@pytest.mark.skipif(not os.environ.get("MONTE_MOTO_BATCH_IMAGE"), reason="Docker-backed Batch test not requested")
def test_moto_batch_runs_actual_worker(tmp_path, monkeypatch):
    import boto3
    import docker
    from botocore.config import Config
    from moto import mock_aws

    image = os.environ["MONTE_MOTO_BATCH_IMAGE"]
    # Refuse an image that isn't already present, so this run never needs a registry or network.
    docker_client = docker.from_env()
    try:
        docker_client.images.get(image)
    finally:
        docker_client.close()
    monkeypatch.setenv("MOTO_DOCKER_NETWORK_MODE", "none")
    monkeypatch.delenv("MOTO_DOCKER_NETWORK_NAME", raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")

    with mock_aws(config={"batch": {"use_docker": True}, "core": {"mock_credentials": True}}):
        session = boto3.Session(aws_access_key_id="testing", aws_secret_access_key="testing",
                                region_name="us-east-1")
        def client(service):
            return session.client(service, config=Config(retries={"total_max_attempts": 1}))

        assert client("sts").get_caller_identity()["Account"] == "123456789012"
        ec2, iam, batch, logs = (client(name) for name in ("ec2", "iam", "batch", "logs"))
        vpc = ec2.create_vpc(CidrBlock="10.61.0.0/16")["Vpc"]["VpcId"]
        subnet = ec2.create_subnet(VpcId=vpc, CidrBlock="10.61.1.0/24")["Subnet"]["SubnetId"]
        group = ec2.create_security_group(GroupName="monte-worker", Description="local Batch test", VpcId=vpc)["GroupId"]
        role = iam.create_role(RoleName="monte-batch-role", AssumeRolePolicyDocument=json.dumps({
            "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {
                "Service": ["batch.amazonaws.com", "ecs-tasks.amazonaws.com"]}, "Action": "sts:AssumeRole"}]
        }))["Role"]["Arn"]
        environment = batch.create_compute_environment(computeEnvironmentName="monte-worker-env", type="MANAGED",
            state="ENABLED", serviceRole=role, computeResources={"type": "FARGATE", "maxvCpus": 4,
            "subnets": [subnet], "securityGroupIds": [group]})["computeEnvironmentArn"]
        queue = batch.create_job_queue(jobQueueName="monte-worker-queue", state="ENABLED", priority=1,
            computeEnvironmentOrder=[{"order": 1, "computeEnvironment": environment}])["jobQueueArn"]
        definition = batch.register_job_definition(jobDefinitionName="monte-worker-job", type="container",
            platformCapabilities=["FARGATE"], containerProperties={"image": image,
                "command": ["python", "-m", "monte_carlo_accelerator.cloud_worker"], "executionRoleArn": role,
                "resourceRequirements": [{"type": "VCPU", "value": "1"}, {"type": "MEMORY", "value": "2048"}]})["jobDefinitionArn"]
        offer = WorkerOffer("aws", "us-east-1", "cpu", "cpu", "unknown", True, True, True, 2, 1_000, .1)
        adapter = AwsBatchAdapter({"us-east-1": batch}, [AwsPool(offer, queue, definition, 1)])
        request = JobRequest("moto-docker-job", Workload(25, 12, 3))
        observation = adapter.observe(request)[0]
        assert observation.offer.availability == "queued", observation
        path = tmp_path / "moto-job.db"
        tracker = JobTracker(path, [adapter])
        record = tracker.dispatch(request)
        assert record.status == "submitted", record
        attempt = record.attempts[0]
        assert adapter.lookup(attempt.destination, attempt.id) == attempt.provider_id
        reopened = JobTracker(path, [adapter])
        assert reopened.dispatch(request).active_attempt_id == attempt.id
        deadline = monotonic() + 60
        while monotonic() < deadline:
            record = reopened.reconcile(request.job_id)
            if record.status in ("succeeded", "failed"):
                break
            sleep(.25)
        assert record.status == "succeeded", (record.status, record.attempts[-1].detail)
        job = batch.describe_jobs(jobs=[attempt.provider_id])["jobs"][0]
        summary = next(item for item in batch.list_jobs(jobQueue=queue, jobStatus="SUCCEEDED")["jobSummaryList"]
                       if item["jobId"] == attempt.provider_id)
        assert summary["container"]["exitCode"] == 0
        events = logs.get_log_events(logGroupName="/aws/batch/job", logStreamName=job["container"]["logStreamName"])["events"]
        result = next(json.loads(event["message"]) for event in events if event["message"].startswith("{"))
        reference = run(worker_environment(request, "cpu", attempt.id))
        assert result["job_id"] == request.job_id and result["attempt_id"] == attempt.id
        assert result["means"] == pytest.approx(reference["means"], rel=1e-12, abs=1e-6)
        assert result["checksums"] == reference["checksums"]
        assert len(reopened.get(request.job_id).attempts) == 1
