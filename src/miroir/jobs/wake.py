"""The wake page as a Scaleway Serverless Function: `miroir.jobs.wake_server`, one file in a zip.

`deploy_wake` makes the namespace, the bucket and the function when they are missing and
refreshes them otherwise. The site's password and the project's Scaleway keys go in the function's
secret environment variables, the only place they are stored; the API keeps them hashed and they
are never on a command line or in a log. Run it again after a code change or a new password.

The function scales to nothing between visits (`min_scale: 0`). It never has more than one
instance, and an instance takes one request at a time, so requests are served in turn: the page
relies on that (`wake_server`). It is public, since the page has its own password.

The keys are the project's: they could not be narrowed to powering one machine on (the project
key may not create IAM keys). Containers are closed to the project, hence a function.

`remove_wake` deletes the function and leaves the bucket, which holds what the page wrote.
`remove_wake_machine` deletes the machine that held the page until 2026-11-05.
"""

from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import httpx

from miroir.config import Settings
from miroir.jobs import wake_server
from miroir.jobs.demo import (
    DEMO_OFFER,
    Demo,
    DemoMachine,
    find_wake,
    read_state,
    site_url,
    wait_site,
    write_state,
)
from miroir.jobs.objects import Bucket, bucket_name
from miroir.jobs.scaleway import JSON, InstanceApi, delete_machine

NAME = "miroir-wake"
RUNTIME = "python312"
HANDLER = "wake_server.handle"
#: The smallest Scaleway sells. The page only makes a few HTTPS calls.
MEMORY_MB = 128
TIMEOUT = "30s"
#: A first deployment took 2 minutes (2026-11-05).
READY_TIMEOUT_S = 10 * 60
#: Its name reaches the DNS about a minute after that.
PAGE_TIMEOUT_S = 5 * 60
POLL_S = 5.0


class FunctionsApi(InstanceApi):
    """The Serverless Functions calls the wake page needs."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None) -> None:
        super().__init__(settings, http)
        self._base = f"functions/v1beta1/regions/{settings.scw_region}"

    def _named(self, kind: str, params: Mapping[str, str | int]) -> JSON | None:
        path, key = f"{self._base}/{kind}", kind
        found = self._pages(path, key, {**params, "name": NAME, "per_page": 50})
        return next((item for item in found if item.get("name") == NAME), None)

    def namespace(self) -> JSON | None:
        return self._named("namespaces", {"project_id": self.project})

    def create_namespace(self) -> JSON:
        body: JSON = {"name": NAME, "project_id": self.project}
        return self._call("POST", f"{self._base}/namespaces", body=body)

    def get_namespace(self, namespace_id: str) -> JSON:
        return self._call("GET", f"{self._base}/namespaces/{namespace_id}")

    def function(self, namespace_id: str) -> JSON | None:
        return self._named("functions", {"namespace_id": namespace_id})

    def create_function(self, namespace_id: str, spec: JSON) -> JSON:
        body: JSON = {**spec, "name": NAME, "namespace_id": namespace_id}
        return self._call("POST", f"{self._base}/functions", body=body)

    def update_function(self, function_id: str, spec: JSON) -> JSON:
        body: JSON = {**spec, "redeploy": False}  # `deploy` does, with the new code
        return self._call("PATCH", f"{self._base}/functions/{function_id}", body=body)

    def get_function(self, function_id: str) -> JSON:
        return self._call("GET", f"{self._base}/functions/{function_id}")

    def delete_function(self, function_id: str) -> None:
        self._call("DELETE", f"{self._base}/functions/{function_id}")

    def upload(self, function_id: str, code: bytes) -> None:
        """To the address Scaleway gives for this size. That address carries its own signature:
        the key does not go with it."""
        params = {"content_length": len(code)}
        path = f"{self._base}/functions/{function_id}/upload-url"
        url = str(self._call("GET", path, params=params)["url"])
        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(code))}
        self._http.put(url, content=code, headers=headers).raise_for_status()

    def deploy(self, function_id: str) -> None:
        self._call("POST", f"{self._base}/functions/{function_id}/deploy", body={})


def wake_zip() -> bytes:
    """The function's code: one file, named as `HANDLER` says."""
    code = Path(wake_server.__file__).read_bytes()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("wake_server.py", code)
    return out.getvalue()


def function_spec(demo: Demo, machine: DemoMachine) -> JSON:
    """The function's settings. Holds secrets: never log it."""
    assert machine.address is not None
    settings = demo.settings
    secrets = settings.wake_secrets()
    return {
        "runtime": RUNTIME,
        "handler": HANDLER,
        "memory_limit": MEMORY_MB,
        "timeout": TIMEOUT,
        "min_scale": 0,
        "max_scale": 1,  # requests served in turn: the page needs it
        "privacy": "public",
        "http_option": "redirected",
        "environment_variables": {
            "WAKE_SERVER_ID": machine.server_id,
            "WAKE_ZONE": machine.zone,
            "WAKE_SITE_URL": site_url(machine.address),
            "WAKE_TYPE": DEMO_OFFER.commercial_type,
            "WAKE_REGION": settings.scw_region,
            "WAKE_BUCKET": bucket_name(settings, Bucket.WAKE),
        },
        "secret_environment_variables": [{"key": k, "value": v} for k, v in secrets.items()],
    }


def make_bucket(settings: Settings) -> None:
    """Every bucket that is missing (`miroir scw buckets`), so this one too."""
    from miroir.jobs.objects import ensure_buckets, s3_client  # noqa: PLC0415

    ensure_buckets(settings, s3_client(settings))


def _ready_namespace(demo: Demo, functions: FunctionsApi) -> str:
    namespace = functions.namespace() or functions.create_namespace()
    namespace_id = str(namespace["id"])
    return _wait_ready(
        demo, lambda: functions.get_namespace(namespace_id), "the wake namespace", namespace_id
    )


def _wait_ready(demo: Demo, read: Callable[[], JSON], what: str, ident: str) -> str:
    end = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < end:
        found = read()
        if found.get("status") == "ready":
            return ident
        if found.get("status") == "error":
            msg = f"{what} failed: {found.get('error_message')}"
            raise RuntimeError(msg)
        demo.sleep(POLL_S)
    msg = f"{what} is not ready after {READY_TIMEOUT_S} s"
    raise TimeoutError(msg)


def deploy_wake(
    demo: Demo,
    machine: DemoMachine,
    functions: FunctionsApi,
    *,
    bucket: Callable[[Settings], None] = make_bucket,
) -> str:
    """Make or refresh the function. Refused when one full session would pass the cap. The
    budget goes first: a page with no budget refuses to wake. Returns the page's address."""
    spec = function_spec(demo, machine)
    state = demo.settle(machine)
    demo.check_budget(demo.settings.demo_max_hours)
    bucket(demo.settings)
    link = demo.wake_link(demo)
    link.send_budget(demo.budget(state, link.sessions()))
    namespace_id = _ready_namespace(demo, functions)
    found = functions.function(namespace_id)
    function = (
        functions.create_function(namespace_id, spec)
        if found is None
        else functions.update_function(str(found["id"]), spec)
    )
    function_id, url = str(function["id"]), f"https://{function['domain_name']}"
    write_state(demo.state_path, replace(read_state(demo.state_path), wake_url=url))
    functions.upload(function_id, wake_zip())
    functions.deploy(function_id)
    _wait_ready(demo, lambda: functions.get_function(function_id), "the wake function", function_id)
    wait_site(f"{url}/sante", PAGE_TIMEOUT_S)
    return url


def remove_wake(demo: Demo, machine: DemoMachine, functions: FunctionsApi) -> None:
    """Delete the function, once the ledger holds what it started. The bucket stays: it costs
    nothing and `deploy_wake` goes on from it."""
    state = demo.settle(machine, need_wake=True)
    if state.wake_open is not None:
        msg = "a session from the wake page is still on: `demo down`, then try again"
        raise RuntimeError(msg)
    namespace = functions.namespace()
    found = None if namespace is None else functions.function(str(namespace["id"]))
    if found is not None:
        functions.delete_function(str(found["id"]))
    write_state(demo.state_path, replace(read_state(demo.state_path), wake_url=None))


def remove_wake_machine(demo: Demo, machine: DemoMachine) -> DemoMachine:
    """Delete the old wake machine with its disk and IP, once the ledger holds its time."""
    old = find_wake(demo.api)
    if old is None:
        msg = "there is no old wake machine"
        raise RuntimeError(msg)
    demo.settle(machine)
    delete_machine(demo.api, old.zone, old.server_id)
    state = read_state(demo.state_path)
    write_state(demo.state_path, replace(state, wake_type=None, wake_paid_until=None))
    return old
