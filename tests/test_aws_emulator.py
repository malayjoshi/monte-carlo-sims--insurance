"""Opt-in AWS Batch integration test against a running official local emulator."""

import os
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit
from uuid import uuid4

import pytest

from monte_carlo_accelerator.cloud_batch import AwsBatchAdapter, AwsPool
from monte_carlo_accelerator.cloud_dispatch import JobRequest, WorkerOffer, Workload
from monte_carlo_accelerator.cloud_jobs import JobTracker


@pytest.mark.skipif(not os.environ.get("MONTE_AWS_EMULATOR_PORT"), reason="local AWS Emulator not requested")
def test_local_aws_batch_lifecycle(tmp_path):
    import boto3
    from botocore.config import Config

    port = int(os.environ["MONTE_AWS_EMULATOR_PORT"])
    image = os.environ.get("MONTE_AWS_EMULATOR_IMAGE")
    run_worker = bool(image)
    image = image or "127.0.0.1:1/monte-smoke:no-image"
    assert image.startswith(("127.0.0.1:", "000000000000.dkr.ecr.us-east-1.amazonaws.com/"))
    folder = Path.home() / ".aws" / "emulator" / str(port)
    endpoint = f"https://127.0.0.1:{port}"
    assert urlsplit(endpoint).hostname == "127.0.0.1"
    # Use explicit emulator credentials and CA, independent of production profiles.
    import configparser
    credentials = configparser.ConfigParser()
    assert credentials.read(folder / "emulator_credentials")
    credentials = credentials["default"]
    assert credentials["aws_access_key_id"].startswith("EMULATOR")
    session = boto3.Session(aws_access_key_id=credentials["aws_access_key_id"],
                            aws_secret_access_key=credentials["aws_secret_access_key"], region_name="us-east-1")
    def client(service):
        return session.client(service, endpoint_url=endpoint, verify=str(folder / "ca.pem"),
                              config=Config(retries={"total_max_attempts": 1}, connect_timeout=5, read_timeout=10))

    assert client("sts").get_caller_identity()["Account"] == "000000000000"
    ec2, batch, iam = client("ec2"), client("batch"), client("iam")
    suffix = uuid4().hex[:10]
    vpc = ec2.create_vpc(CidrBlock="10.61.0.0/16")["Vpc"]["VpcId"]
    subnet = ec2.create_subnet(VpcId=vpc, CidrBlock="10.61.1.0/24")["Subnet"]["SubnetId"]
    igw = ec2.create_internet_gateway()["InternetGateway"]["InternetGatewayId"]
    ec2.attach_internet_gateway(InternetGatewayId=igw, VpcId=vpc)
    route = ec2.create_route_table(VpcId=vpc)["RouteTable"]["RouteTableId"]
    ec2.create_route(RouteTableId=route, DestinationCidrBlock="0.0.0.0/0", GatewayId=igw)
    ec2.associate_route_table(RouteTableId=route, SubnetId=subnet)
    sg = ec2.create_security_group(GroupName="monte-" + suffix, Description="local smoke test", VpcId=vpc)["GroupId"]
    role = iam.create_role(RoleName="monte-task-" + suffix, AssumeRolePolicyDocument='{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ecs-tasks.amazonaws.com"},"Action":"sts:AssumeRole"}]}')["Role"]["Arn"]
    iam.put_role_policy(RoleName="monte-task-" + suffix, PolicyName="worker-image-and-logs", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Resource": "*", "Action": [
            "ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability",
            "logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"]}]}))
    ce = batch.create_compute_environment(computeEnvironmentName="monte-ce-" + suffix, type="MANAGED", state="ENABLED",
                                         computeResources={"type": "FARGATE", "maxvCpus": 4, "subnets": [subnet], "securityGroupIds": [sg]})["computeEnvironmentArn"]
    queue = batch.create_job_queue(jobQueueName="monte-queue-" + suffix, state="ENABLED", priority=1,
                                   computeEnvironmentOrder=[{"order": 1, "computeEnvironment": ce}])["jobQueueArn"]
    definition = batch.register_job_definition(jobDefinitionName="monte-worker-" + suffix, type="container",
                                                platformCapabilities=["FARGATE"], containerProperties={
                                                    "image": image, "command": ["python", "-m", "monte_carlo_accelerator.cloud_worker"],
                                                    "executionRoleArn": role, "networkConfiguration": {"assignPublicIp": "ENABLED"}, "resourceRequirements": [
                                                        {"type": "VCPU", "value": "1"}, {"type": "MEMORY", "value": "2048"}]})["jobDefinitionArn"]
    profile = WorkerOffer("aws", "us-east-1", "cpu", "cpu", "unknown", True, True, True, 2, 1000, .1)
    adapter = AwsBatchAdapter({"us-east-1": batch}, [AwsPool(profile, queue, definition, 1)])
    request = JobRequest("emulator-job-" + suffix, Workload(10, 10, 2))
    deadline = monotonic() + 20
    while monotonic() < deadline:
        observation = adapter.observe(request)[0]
        if observation.offer.availability == "queued":
            break
        sleep(.25)
    assert observation.offer.availability == "queued", observation
    tracker = JobTracker(tmp_path / "emulator.db", [adapter])
    record = tracker.dispatch(request)
    assert record.status == "submitted", record
    attempt = record.attempts[0]
    assert adapter.lookup(attempt.destination, attempt.id) == attempt.provider_id
    reopened = JobTracker(tmp_path / "emulator.db", [adapter])
    assert reopened.dispatch(request).active_attempt_id == attempt.id
    if not run_worker:
        reopened.cancel(request.job_id)
        deadline = monotonic() + 40
        while monotonic() < deadline:
            record = reopened.reconcile(request.job_id)
            if record.status in ("cancelled", "failed"):
                break
            sleep(.25)
        assert record.status == "cancelled", record
        return
    deadline = monotonic() + 60
    while monotonic() < deadline:
        record = reopened.reconcile(request.job_id)
        if record.status in ("succeeded", "failed"):
            break
        sleep(.25)
    assert record.status == "succeeded", record
    details = batch.describe_jobs(jobs=[attempt.provider_id])["jobs"][0]
    stream = details["container"]["logStreamName"]
    logs = client("logs")
    deadline = monotonic() + 10
    result = None
    while monotonic() < deadline:
        events = logs.get_log_events(logGroupName="/aws/batch/job", logStreamName=stream)["events"]
        for event in events:
            try:
                candidate = json.loads(event["message"])
            except ValueError:
                continue
            if candidate.get("attempt_id") == attempt.id:
                result = candidate
        if result:
            break
        sleep(.25)
    assert result and result["job_id"] == request.job_id and result["backend"] == "cpu"
    assert len(result["checksums"]) == 4
