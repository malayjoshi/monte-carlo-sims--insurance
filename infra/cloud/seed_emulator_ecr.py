"""Load a single Linux worker image from a modern Docker-save OCI archive.

This script writes exclusively to the official loopback AWS Emulator ECR. It uses
ECR's layer-upload and PutImage APIs rather than a Docker Registry manifest PUT.
"""

import argparse
import configparser
import hashlib
import json
from pathlib import Path
import tarfile

import boto3
from botocore.config import Config


_MANIFEST_TYPE = "application/vnd.docker.distribution.manifest.v2+json"
_CONFIG_TYPE = "application/vnd.docker.container.image.v1+json"
_LAYER_TYPE = "application/vnd.docker.image.rootfs.diff.tar.gzip"


def emulator_client(port: int):
    folder = Path.home() / ".aws" / "emulator" / str(port)
    credentials = configparser.ConfigParser()
    if not credentials.read(folder / "emulator_credentials"):
        raise ValueError("No credentials file for this emulator port")
    values = credentials["default"]
    if not values["aws_access_key_id"].startswith("EMULATOR"):
        raise ValueError("Refusing non-emulator credentials")
    session = boto3.Session(aws_access_key_id=values["aws_access_key_id"],
                            aws_secret_access_key=values["aws_secret_access_key"], region_name="us-east-1")
    options = {"endpoint_url": f"https://127.0.0.1:{port}", "verify": str(folder / "ca.pem"),
               "config": Config(retries={"total_max_attempts": 1}, connect_timeout=5, read_timeout=30)}
    if session.client("sts", **options).get_caller_identity()["Account"] != "000000000000":
        raise RuntimeError("Refusing a non-emulator AWS account")
    return session.client("ecr", **options)


def _read_blob(archive, descriptor):
    digest = descriptor["digest"]
    algorithm, value = digest.split(":", 1)
    if algorithm != "sha256" or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"Unsupported blob digest: {digest}")
    data = archive.extractfile(f"blobs/sha256/{value}").read()
    if hashlib.sha256(data).hexdigest() != value or len(data) != descriptor["size"]:
        raise ValueError(f"Archive blob digest or size mismatch: {digest}")
    return data


def seed(ecr, archive_path: Path, repository: str, tag: str) -> str:
    try:
        repo = ecr.create_repository(repositoryName=repository)["repository"]
    except ecr.exceptions.RepositoryAlreadyExistsException:
        repo = ecr.describe_repositories(repositoryNames=[repository])["repositories"][0]
    with tarfile.open(archive_path) as archive:
        index = json.load(archive.extractfile("index.json"))
        images = index["manifests"]
        if len(images) != 1:
            raise ValueError("Save exactly one image and platform in the Docker archive")
        manifest = json.loads(_read_blob(archive, images[0]))
        supported_layers = {_LAYER_TYPE, "application/vnd.oci.image.layer.v1.tar+gzip"}
        if any(layer["mediaType"] not in supported_layers for layer in manifest["layers"]):
            raise ValueError("Docker image archive must contain gzip-compressed layers")
        for descriptor in [manifest["config"], *manifest["layers"]]:
            digest = descriptor["digest"]
            data = _read_blob(archive, descriptor)
            existing = ecr.batch_check_layer_availability(repositoryName=repository, layerDigests=[digest])
            if any(layer.get("layerAvailability") == "AVAILABLE" for layer in existing.get("layers", [])):
                continue
            initiated = ecr.initiate_layer_upload(repositoryName=repository)
            upload = initiated["uploadId"]
            part_size = min(initiated.get("partSize", 5 * 1024**2), 5 * 1024**2)
            for start in range(0, len(data), part_size):
                part = data[start:start + part_size]
                ecr.upload_layer_part(repositoryName=repository, uploadId=upload, partFirstByte=start,
                                      partLastByte=start + len(part) - 1, layerPartBlob=part)
            ecr.complete_layer_upload(repositoryName=repository, uploadId=upload, layerDigests=[digest])
        manifest["mediaType"] = _MANIFEST_TYPE
        manifest["config"]["mediaType"] = _CONFIG_TYPE
        for layer in manifest["layers"]:
            layer["mediaType"] = _LAYER_TYPE
        payload = json.dumps(manifest, separators=(",", ":"))
        try:
            ecr.put_image(repositoryName=repository, imageTag=tag, imageManifest=payload,
                          imageManifestMediaType=_MANIFEST_TYPE)
        except ecr.exceptions.ImageAlreadyExistsException:
            pass
    uri = repo["repositoryUri"]
    if not uri.startswith("127.0.0.1:"):
        raise RuntimeError("Emulator returned an unexpected non-loopback registry URI")
    return f"{uri}:{tag}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--repository", default="monte-worker-local")
    parser.add_argument("--tag", default="local-test")
    args = parser.parse_args()
    print(seed(emulator_client(args.port), args.archive, args.repository, args.tag))


if __name__ == "__main__":
    main()
