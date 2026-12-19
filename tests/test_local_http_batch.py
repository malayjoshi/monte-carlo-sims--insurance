"""Loopback integration against simulated Azure and Google Batch endpoints."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import ssl
import subprocess
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from monte_carlo_accelerator.cloud_batch import AzureBatchAdapter, AzurePool, GoogleBatchAdapter, GooglePool, JsonHttpClient
from monte_carlo_accelerator.cloud_dispatch import JobRequest, WorkerOffer, Workload
from monte_carlo_accelerator.cloud_jobs import JobTracker
from monte_carlo_accelerator.cloud_worker import run


@pytest.mark.skipif(not os.environ.get("MONTE_LOCAL_HTTP_TEST"), reason="local HTTPS integration not requested")
def test_azure_and_google_http_projection_lifecycle(tmp_path):
    if not shutil.which("openssl"):
        pytest.skip("openssl needed for temporary loopback TLS certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key),
                    "-out", str(cert)], check=True, capture_output=True)
    azure_jobs, google_jobs, results = {}, {}, {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def _reply(self, payload, status=200):
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self):
            if self.headers.get("Authorization") != "Bearer local-only":
                self._reply({}, 401)
                return False
            return True

        def do_GET(self):
            if not self._authorized(): return
            path = urlsplit(self.path).path
            if path == "/pools/pool":
                return self._reply({"state": "active", "targetDedicatedNodes": 1, "taskSlotsPerNode": 1})
            if path == "/pools/pool/nodes":
                return self._reply({"value": [{"state": "idle", "schedulingState": "enabled", "runningTaskSlotsCount": 0}]})
            if path == "/jobs":
                return self._reply({"value": []})
            if path == "/compute/v1/projects/project/regions/region":
                return self._reply({"status": "UP", "quotas": [{"metric": "CPUS", "limit": 10, "usage": 0}]})
            if path == "/v1/projects/project/locations/region/jobs":
                return self._reply({"jobs": []})
            if path.startswith("/jobs/"):
                identity = path.split("/")[2]
                if identity not in azure_jobs: return self._reply({}, 404)
                if path.endswith("/tasks/projection"):
                    return self._reply({"state": "completed", "executionInfo": {"result": "success", "exitCode": 0}})
                return self._reply(azure_jobs[identity])
            if path.startswith("/v1/projects/project/locations/region/jobs/"):
                name = path.removeprefix("/v1/")
                return self._reply(google_jobs[name]) if name in google_jobs else self._reply({}, 404)
            return self._reply({}, 404)

        def do_POST(self):
            if not self._authorized(): return
            parsed = urlsplit(self.path)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if parsed.path == "/jobs":
                assert parse_qs(parsed.query)["api-version"] == ["2025-06-01"]
                ident = body["id"]
                env = {item["name"]: item["value"] for item in body["jobManagerTask"]["environmentSettings"]}
                results["azure"] = run(env)
                azure_jobs[ident] = {"state": "completed", "metadata": body["metadata"], "executionInfo": {"terminateReason": "JMComplete"}}
                return self._reply({}, 201)
            if parsed.path == "/v1/projects/project/locations/region/jobs":
                ident = parse_qs(parsed.query)["jobId"][0]
                name = parsed.path.removeprefix("/v1/") + "/" + ident
                env = body["taskGroups"][0]["taskSpec"]["environment"]["variables"]
                results["gcp"] = run(env)
                google_jobs[name] = {"name": name, "labels": body["labels"], "status": {"state": "SUCCEEDED"}}
                return self._reply(google_jobs[name])
            return self._reply({}, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert, key)
    server.socket = server_context.wrap_socket(server.socket, server_side=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"https://127.0.0.1:{server.server_port}"
        client = JsonHttpClient(endpoint, lambda: "local-only", ssl_context=ssl.create_default_context(cafile=str(cert)))
        def profile(provider):
            return WorkerOffer(provider, "region", "pool", "cpu", "unknown", True, True, True, 16, 1000, .1)
        azure = AzureBatchAdapter({"region": client}, [AzurePool(profile("azure"), "pool", "worker:local")])
        google = GoogleBatchAdapter(client, client, [GooglePool(profile("gcp"), "project", "worker:local", "n1-standard-4", 4,
                                                              8192, {"CPUS": 4}, "worker@example.test")])
        for adapter in (azure, google):
            job = JobRequest(adapter.provider + "-job", Workload(10, 5, 2))
            path = tmp_path / (adapter.provider + ".db")
            tracker = JobTracker(path, [adapter])
            record = tracker.dispatch(job)
            assert record.status == "submitted"
            reopened = JobTracker(path, [adapter])
            assert reopened.reconcile(job.job_id).status == "succeeded"
            assert len(reopened.dispatch(job).attempts) == 1
        assert results["azure"]["checksums"] == results["gcp"]["checksums"]
        assert results["azure"]["means"] == results["gcp"]["means"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
