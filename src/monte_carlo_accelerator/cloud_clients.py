"""Optional credential factories. Creating a client never provisions resources."""

from threading import Lock

from .cloud_batch import JsonHttpClient


def aws_batch_client(region: str, *, session=None, endpoint_url=None, verify=None):
    import boto3
    from botocore.config import Config

    session = session or boto3.Session(region_name=region)
    return session.client("batch", region_name=region, endpoint_url=endpoint_url, verify=verify,
                          config=Config(retries={"total_max_attempts": 1}, connect_timeout=5, read_timeout=30))


def azure_batch_client(endpoint: str, *, credential=None):
    if credential is None:
        from azure.identity import DefaultAzureCredential
        credential = DefaultAzureCredential()
    return JsonHttpClient(endpoint, lambda: credential.get_token("https://batch.core.windows.net/.default").token)


def google_batch_clients(*, credential=None):
    import google.auth
    from google.auth.transport.requests import Request

    scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    if credential is None:
        credential, _ = google.auth.default(scopes=scopes)
    if getattr(credential, "requires_scopes", False):
        credential = credential.with_scopes(scopes)
    lock = Lock()
    request = Request()

    def token():
        with lock:
            if not credential.valid:
                credential.refresh(request)
            return credential.token

    return (JsonHttpClient("https://batch.googleapis.com", token),
            JsonHttpClient("https://compute.googleapis.com", token))
