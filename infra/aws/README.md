# AWS hosted job service

AWS is the only enabled hosted provider. Azure Batch and Google Cloud Batch stay in the local adapter test suite. This stack is a deployment proposal tested locally, with no cloud resources created.

## Architecture

```mermaid
flowchart LR
    U[Client] -->|JWT| G[API Gateway]
    C[Cognito] --> G
    G --> L[Lambda job API]
    U <-->|Signed PUT / GET| S[(Versioned S3 artifacts)]
    L -->|Job and outbox in one transaction| D[(Private PostgreSQL)]
    D --> F[ECS Fargate controller]
    F --> Q[SQS dispatch queue]
    Q --> E[Decision engine]
    E -->|Standard / Rush| B[AWS Batch]
    B --> CPU[CPU EC2 worker]
    B --> GPU[GPU EC2 worker]
    CPU --> S
    GPU --> S
    B --> R[EventBridge]
    R --> V[SQS reconciliation queue]
    V --> F
    F -->|Read and verify manifest| S
    F -->|Commit verified result| D
    L -->|Status and result URL| U
```

Private subnets, private AWS API endpoints, roles, encrypted database and bucket, immutable ECR images and encrypted queues are defined in `architecture.json` and `registry.json`. Only the authenticated API can submit jobs. The worker reads an immutable portfolio version, writes the attempt result, then writes the manifest. The controller verifies the manifest, result hash, request, attempt and execution mode before recording success. Queue deliveries are at least once, and the database claim prevents duplicate submission. An ambiguous Batch submission stays claimed for reconciliation.

## Local tests

Run from the repository root. A Docker daemon, Python virtual environment and an already available PostgreSQL image are needed. The following uses disposable local services and fake credentials.

```bash
python -m pip install -e '.[dev,local-hosted-test]'
docker build -f infra/cloud/Dockerfile --build-arg 'INSTALL_EXTRA=[worker-aws]' -t monte-worker:hosted-e2e .
docker run --rm -d --name monte-job-ledger-e2e \
  -e POSTGRES_DB=monte -e POSTGRES_USER=monte \
  -e POSTGRES_PASSWORD=local-monte-test-only \
  -p 127.0.0.1:32770:5432 postgres:17-alpine
MONTE_HOSTED_TEST_IMAGE=monte-worker:hosted-e2e \
MONTE_LOCAL_POSTGRES_DSN='postgresql://monte:local-monte-test-only@127.0.0.1:32770/monte' \
MONTE_LOCAL_HTTP_TEST=1 MONTE_MOTO_BATCH_IMAGE=monte-worker:hosted-e2e \
python -m pytest -q
docker stop monte-job-ledger-e2e
```

The hosted test uses a loopback HTTP gateway with fixture identities, real PostgreSQL, Moto's local S3/SQS/Batch APIs, a real Docker CPU worker and a versioned artifact download. The existing official AWS Emulator integration tests separately exercise Batch control-plane and private ECR image pull. See `docs/CLOUD_BATCH.md` for that setup. Azure and Google tests use loopback HTTP fixtures. These checks do not exercise live Cognito, IAM enforcement, VPC networking, RDS TLS, actual GPU hardware or the CloudFormation deployment.

## Job API

All routes require a Cognito JWT; writes and reads are scoped to its issuer and subject.

| Method and path | Behavior |
| --- | --- |
| POST /inputs | Request a signed CSV upload using byte length and SHA-256 |
| POST /jobs | Register a budgeted job with an Idempotency-Key header |
| GET /jobs/{job_id} | Status, attempts and decision explanation |
| GET /jobs/{job_id}/result | Verified version-pinned result URL |
| POST /jobs/{job_id}/cancel | Durable cancel request |

For a CSV upload, provide the returned headers with the PUT, then pass the object key, response version ID, SHA-256 and byte length as `portfolio_input` on the job request. The default workload deadline is 24 hours and applies to dispatch eligibility. Runtime estimates and budget are estimates, not billing caps; the stack also has a 24-hour maximum Batch attempt duration.

Example synthetic submission body:

```json
{
  "workload": {"policies": 1000, "scenarios": 100, "years": 30},
  "priority": "standard",
  "backend": "auto",
  "budget_usd": 1.0,
  "deadline_seconds": 3600
}
```

## Future approved AWS rollout

1. Validate the templates locally with `cfn-lint -t infra/aws/registry.json infra/aws/architecture.json -r ap-south-1`. Review a CloudFormation change set and costs before creating anything. The interface endpoints, RDS and controller have ongoing charges.
2. Create the separate ECR registry stack. Build and publish CPU `worker-aws`, GPU `worker-gpu`, API and controller images, build the Lambda image for linux/amd64 without multi-architecture provenance, then supply their same-region digest URIs to the main stack. The RDS CA bundle is the public AWS trust bundle and should be refreshed from its official source before release.
3. Supply measured throughput, startup and current regional hourly rates for each pool. Confirm EC2 quotas before enabling its quota gate. The Batch adapter checks queue state, compute-environment capacity and backlog. It cannot guarantee an EC2 slot. Evaluate quota probes separately before relying on automated account quota observations.
4. Leave ControllerDesiredCount at zero initially. Run the one-time BootstrapTask in the private subnets with the AppSecurityGroup. Verify its exit code before updating the controller count to one. The API and controller use the app role in PostgreSQL and verify RDS TLS using the bundled CA. The bootstrap task alone reads the master secret.
5. Create an authorized Cognito test user, run a small budgeted submission, verify AWS Batch identity and S3 versions, then repeat for GPU after its hardware is available. Monitor both DLQs. RDS deletion protection must be explicitly disabled before removing the stack.
6. Keep Azure and Google disabled. Future activation requires their own cloud accounts, federated workload identity, approved regional data transfer and a live smoke test.

The main formatted JSON template may exceed the direct CloudFormation API body limit. Use an approved template upload or create a compact copy with `python -m json.tool --compact infra/aws/architecture.json > /tmp/monte-stack.json` when the deployment is authorized.

References: [AWS Batch private endpoints](https://docs.aws.amazon.com/batch/latest/userguide/vpc-endpoint-create.html), [ECR private endpoints](https://docs.aws.amazon.com/AmazonECR/latest/userguide/vpc-endpoints.html), [RDS certificate bundles](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/UsingWithRDS.SSL.html).
