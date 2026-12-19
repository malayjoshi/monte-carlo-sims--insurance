"""Immutable S3 inputs and attempt-scoped result publication."""

import base64
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
import re
from typing import Mapping

from .models import ActuarialAssumptions


class ResultPending(RuntimeError):
    """A succeeded provider job has no complete result manifest yet."""


class ResultInvalid(RuntimeError):
    """Result bytes, identity or manifest failed verification."""


def _json_bytes(value: Mapping) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _checksum(data: bytes) -> str:
    return base64.b64encode(sha256(data).digest()).decode()


def _missing(error) -> bool:
    return getattr(error, "response", {}).get("Error", {}).get("Code") in {"NoSuchKey", "NoSuchVersion", "404", "NotFound"}


def attempt_prefix(job_id: str, attempt_id: str) -> str:
    for value in (job_id, attempt_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
            raise ValueError("invalid job or attempt identifier")
    return f"jobs/{job_id}/attempts/{attempt_id}"


class S3Artifacts:
    def __init__(self, client, bucket: str, *, max_input_bytes: int = 64 * 1024**2):
        self.client = client
        self.bucket = bucket
        self.max_input_bytes = max_input_bytes

    def _get(self, key: str, *, version: str | None = None, limit: int) -> tuple[bytes, str | None]:
        args = {"Bucket": self.bucket, "Key": key}
        if version is not None:
            args["VersionId"] = version
        response = self.client.get_object(**args)
        with response["Body"] as body:
            if response["ContentLength"] > limit:
                raise ResultInvalid("artifact exceeds allowed size")
            data = body.read(limit + 1)
        if len(data) != response["ContentLength"] or len(data) > limit:
            raise ResultInvalid("artifact length mismatch")
        actual_version = response.get("VersionId")
        if version is not None and actual_version != version:
            raise ResultInvalid("artifact version mismatch")
        return data, actual_version

    def _put_once(self, key: str, data: bytes) -> str:
        result = self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType="application/json",
                                        ChecksumAlgorithm="SHA256", ChecksumSHA256=_checksum(data), IfNoneMatch="*")
        version = result.get("VersionId")
        if not version or version == "null":
            raise RuntimeError("result storage must have versioning enabled")
        return version

    def validate_input(self, source) -> None:
        if source.byte_length > self.max_input_bytes:
            raise ValueError("portfolio exceeds allowed size")
        info = self.client.head_object(Bucket=self.bucket, Key=source.key, VersionId=source.version_id,
                                       ChecksumMode="ENABLED")
        if (info.get("VersionId") != source.version_id or info["ContentLength"] != source.byte_length
                or info.get("ChecksumSHA256") != base64.b64encode(bytes.fromhex(source.sha256)).decode()):
            raise ValueError("portfolio object does not match its version, length and checksum")

    def read_input(self, source) -> bytes:
        data, _ = self._get(source.key, version=source.version_id, limit=self.max_input_bytes)
        if len(data) != source.byte_length or sha256(data).hexdigest() != source.sha256:
            raise ResultInvalid("portfolio input checksum or length mismatch")
        return data

    def upload_url(self, key: str, byte_length: int, checksum: str, *, expires=300) -> dict:
        if not 0 < byte_length <= self.max_input_bytes:
            raise ValueError("invalid portfolio size")
        checksum_b64 = base64.b64encode(bytes.fromhex(checksum)).decode()
        headers = {"Content-Type": "text/csv", "Content-Length": str(byte_length), "x-amz-checksum-sha256": checksum_b64, "x-amz-sdk-checksum-algorithm": "SHA256"}
        url = self.client.generate_presigned_url("put_object", Params={"Bucket": self.bucket, "Key": key,
            "ContentType": "text/csv", "ContentLength": byte_length, "ChecksumAlgorithm": "SHA256", "ChecksumSHA256": checksum_b64}, ExpiresIn=expires)
        return {"key": key, "url": url, "headers": headers, "expires_in": expires}

    def publish(self, result: dict) -> dict:
        prefix = attempt_prefix(result["job_id"], result["attempt_id"])
        payload = _json_bytes(result)
        if len(payload) > 1024**2:
            raise ValueError("result summary exceeds allowed size")
        key = prefix + "/result.json"
        version = self._put_once(key, payload)
        manifest = {"schema": 1, "job_id": result["job_id"], "attempt_id": result["attempt_id"],
                    "result_key": key, "result_version": version, "sha256": sha256(payload).hexdigest(),
                    "bytes": len(payload)}
        self._put_once(prefix + "/manifest.json", _json_bytes(manifest))
        return manifest

    def verify(self, job, attempt) -> dict:
        prefix = attempt_prefix(job.job_id, attempt.id)
        manifest_key = prefix + "/manifest.json"
        try:
            manifest_bytes, manifest_version = self._get(manifest_key, limit=16 * 1024)
        except Exception as error:
            if _missing(error):
                raise ResultPending("result manifest is missing") from error
            raise
        try:
            manifest = json.loads(manifest_bytes)
            expected_key = prefix + "/result.json"
            if (manifest["schema"] != 1 or manifest["job_id"] != job.job_id or manifest["attempt_id"] != attempt.id
                    or manifest["result_key"] != expected_key or not manifest_version or manifest_version == "null"
                    or not manifest["result_version"] or manifest["result_version"] == "null"):
                raise ResultInvalid("result manifest correlation mismatch")
            try:
                data, _ = self._get(expected_key, version=manifest["result_version"], limit=1024**2)
            except Exception as error:
                if _missing(error):
                    raise ResultInvalid("manifest references a missing result version") from error
                raise
            if len(data) != manifest["bytes"] or sha256(data).hexdigest() != manifest["sha256"]:
                raise ResultInvalid("result checksum or length mismatch")
            result = json.loads(data)
            if result["job_id"] != job.job_id or result["attempt_id"] != attempt.id:
                raise ResultInvalid("result correlation mismatch")
            if result["policies"] != job.workload.policies or result["scenarios"] != job.workload.scenarios:
                raise ResultInvalid("result workload mismatch")
            expected_assumptions = asdict(job.assumptions or ActuarialAssumptions(projection_years=job.workload.years))
            if result["assumptions"] != expected_assumptions or result["portfolio_seed"] != job.portfolio_seed:
                raise ResultInvalid("result assumptions or seed mismatch")
            if result.get("portfolio_input") != (asdict(job.portfolio_input) if job.portfolio_input else None):
                raise ResultInvalid("result portfolio identity mismatch")
            if result["backend"] not in {"cpu", "gpu"} or (job.backend != "auto" and result["backend"] != job.backend):
                raise ResultInvalid("result backend mismatch")
            contract = getattr(attempt, "execution_contract", None)
            if contract and any(result.get(name) != value for name, value in contract.items()):
                raise ResultInvalid("result execution contract mismatch")
            if type(result.get("cpu_workers")) is not int or result.get("mode") not in ("single_cpu", "multicore_cpu", "fixed_gpu", "adaptive_gpu"):
                raise ResultInvalid("result execution metadata is invalid")
            components = ("premium_pv", "claim_pv", "expense_pv", "net_cashflow_pv")
            if any(type(result["means"][name]) not in (int, float) or not isfinite(result["means"][name]) or not re.fullmatch(r"[0-9a-f]{64}", result["checksums"][name]) for name in components):
                raise ResultInvalid("invalid projection summary")
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ResultInvalid("malformed result manifest or summary") from error
        return {**manifest, "manifest_key": manifest_key, "manifest_version": manifest_version}

    def download_url(self, committed: dict, *, expires=300) -> str:
        return self.client.generate_presigned_url("get_object", Params={"Bucket": self.bucket,
            "Key": committed["result_key"], "VersionId": committed["result_version"]}, ExpiresIn=expires)
