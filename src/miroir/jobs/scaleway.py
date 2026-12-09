"""Scaleway GPU machines, driven from the Mac: start one, use it, always delete it.

A machine is a GPU OS instance (Ubuntu with the NVIDIA driver, Docker and the NVIDIA container
toolkit) with one block volume and a dynamic routed IPv4, made through the Instance API.
`gpu_machine` creates one and deletes it, with its volume and IP, when its block ends: on
success, on error, on Ctrl-C and on SIGTERM or SIGHUP. GPUs are often short ("scarce"), so it
tries each of `OFFERS` in turn. Every machine carries the `miroir` tag: `leftovers` lists what
a crashed Mac left behind in `ZONES`, and `delete_leftovers` removes it. The worker on the
machine also deletes it at its deadline (`miroir.remote.worker`).

The demo machine (`miroir.jobs.demo`) and the old wake machine are the two exceptions: the
first lives on, powered off between demos, and the second stays on until it is removed
(`miroir.jobs.wake.remove_wake_machine`). They carry
the `miroir-demo` and `miroir-wake` tags too; `leftovers` lists them and `delete_leftovers`
never touches them.

Money: the price list below, in euros per hour without VAT, from Scaleway's public catalogue
(`api.scaleway.com/product-catalog/v2alpha1/public-catalog/products`, read 2026-11-03),
rounded up. Scaleway bills a machine by the minute while it exists; each one is written, with
its whole life, to its own ledger (`Settings.scaleway_dir`), apart from the OpenRouter budget,
and a machine is refused when its longest life (`max_hours`) would take the ledger past
`scw_budget_eur`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import cast

import httpx

from miroir.config import Settings
from miroir.jobs.durable import append_lines, locked, read_lines

logger = logging.getLogger(__name__)

API_URL = "https://api.scaleway.com"
#: Ubuntu 24.04 with the NVIDIA driver, Docker and the NVIDIA container toolkit.
IMAGE_LABEL = "ubuntu_noble_gpu_os_12"
#: Plain Ubuntu 24.04, for machines without a GPU (`CPU_OFFERS`).
CPU_IMAGE_LABEL = "ubuntu_noble"
#: Root volume: the Docker image (about 15 GB) and model weights.
ROOT_GB = 100
TAG = "miroir"
#: The demo machine's own tag, beside `TAG`: `delete_leftovers` leaves it alone.
DEMO_TAG = "miroir-demo"
#: The old wake machine's: kept too, and not the demo machine (`find_demo` reads `DEMO_TAG`).
WAKE_TAG = "miroir-wake"
#: How long a machine may take to reach "running" once powered on.
BOOT_TIMEOUT_S = 15 * 60
#: How long deleting a machine may take before it is reported as left behind.
DELETE_TIMEOUT_S = 10 * 60
POLL_S = 5.0
STOCK_PER_PAGE = 100


@dataclass(frozen=True, slots=True)
class Offer:
    zone: str
    commercial_type: str
    eur_per_hour: float
    image: str = IMAGE_LABEL
    root_gb: int = ROOT_GB
    volume_type: str = "sbs_volume"

    @property
    def eur_per_s(self) -> float:
        return self.eur_per_hour / 3600


#: Tried in order until one starts. L4 (24 GB) holds every model the jobs use. The catalogue
#: bills both by the minute: €0.013125 (L4) and €0.024498 (L40S).
#: The machine a bundle with a form is served on (`miroir.web.vector_index`), price rounded up.
SERVE_OFFER = Offer("fr-par-2", "POP2-HM-8C-64G", 0.42, CPU_IMAGE_LABEL)
OFFERS = (
    Offer("fr-par-2", "L4-1-24G", 0.79),
    Offer("pl-waw-2", "L4-1-24G", 0.79),
    Offer("fr-par-2", "L40S-1-48G", 1.47),
)
#: Named on the command line for a run that takes what stock gives (`--offer`).
ANY_GPU_OFFERS = (
    *OFFERS,
    Offer("fr-par-1", "L4-1-24G", 0.79),
)
#: Machines without a GPU, for downloading images and building index bundles: many cores
#: (`POP2-HC`, then the older `GP1-M`), or much memory (`MEMORY_OFFERS`). Hand-entered prices,
#: rounded up.
CPU_OFFERS = (
    Offer("fr-par-2", "POP2-HC-16C-32G", 0.43, CPU_IMAGE_LABEL),
    Offer("fr-par-1", "POP2-HC-16C-32G", 0.43, CPU_IMAGE_LABEL),
    Offer("fr-par-1", "GP1-M", 0.40, CPU_IMAGE_LABEL),
    Offer("fr-par-2", "POP2-16C-64G", 0.60, CPU_IMAGE_LABEL),
)
#: For slow, gentle work: two cores and a small disk, with its IP (€0.0735 + €0.0026 + €0.005
#: an hour, read 2026-11-05, rounded up).
SMALL_OFFERS = (
    Offer("fr-par-2", "POP2-2C-8G", 0.09, CPU_IMAGE_LABEL, 20),
    Offer("fr-par-1", "POP2-2C-8G", 0.09, CPU_IMAGE_LABEL, 20),
)
MEMORY_OFFERS = (
    Offer("fr-par-2", "POP2-HM-16C-128G", 1.05, CPU_IMAGE_LABEL, 300),
    Offer("fr-par-1", "GP1-L", 0.77, CPU_IMAGE_LABEL, 300),
    Offer("fr-par-1", "POP2-HM-16C-128G", 1.05, CPU_IMAGE_LABEL, 300),
)
#: Zones `leftovers` looks in: every zone an offer names.
ZONES = tuple(
    dict.fromkeys(o.zone for o in (*ANY_GPU_OFFERS, *CPU_OFFERS, *SMALL_OFFERS, *MEMORY_OFFERS))
)
#: Euros to dollars, rounded up, for run costs in dollars (`RunInfo.cost_usd`).
EUR_TO_USD = 1.20

JSON = dict[str, object]


class ScalewayError(RuntimeError):
    """The API refused a request. `kind` is its error type, e.g. "out_of_stock"."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(f"Scaleway API {status} {kind}: {message}")
        self.status = status
        self.kind = kind


class NoMachineError(RuntimeError):
    """No offer could start a machine."""


def out_of_stock(err: ScalewayError) -> bool:
    text = str(err).lower()
    return err.kind == "out_of_stock" or "out of stock" in text or "no capacity" in text


class InstanceApi:
    """The few Instance and Block Storage calls a machine needs. The key never leaves headers."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None) -> None:
        if not settings.scaleway_configured:
            msg = "Scaleway is not set up: SCW_ACCESS_KEY, SCW_SECRET_KEY, SCW_DEFAULT_PROJECT_ID"
            raise RuntimeError(msg)
        assert settings.scw_secret_key is not None
        self.project = cast("str", settings.scw_project_id)
        self._http = http or httpx.Client(timeout=60.0)
        self._headers = {"X-Auth-Token": settings.scw_secret_key.get_secret_value()}

    def close(self) -> None:
        self._http.close()

    def _call(
        self,
        method: str,
        path: str,
        *,
        body: JSON | None = None,
        params: Mapping[str, str | int] | None = None,
        content: bytes | None = None,
    ) -> JSON:
        headers = dict(self._headers)
        if content is not None:
            headers["Content-Type"] = "text/plain"
        response = self._http.request(
            method, f"{API_URL}/{path}", json=body, params=params, content=content, headers=headers
        )
        if response.status_code >= 400:
            try:
                error = cast("JSON", response.json())
            except ValueError:
                error = {"message": response.text[:300]}
            kind = str(error.get("type", "unknown"))
            message = str(error.get("message", ""))
            if error.get("details"):
                message += f" {error['details']}"
            raise ScalewayError(response.status_code, kind, message)
        if not response.content:
            return {}
        return cast("JSON", response.json())

    def _pages(self, path: str, key: str, params: Mapping[str, str | int]) -> Iterator[JSON]:
        page = 1
        while True:
            found = cast(
                "list[JSON]", self._call("GET", path, params={**params, "page": page})[key]
            )
            yield from found
            if len(found) < int(params.get("per_page", 50)):
                return
            page += 1

    # --- servers ----------------------------------------------------------------------------

    def create_server(
        self, offer: Offer, name: str, tags: Sequence[str], *, ip_id: str | None = None
    ) -> JSON:
        """A server with a new dynamic IPv4, or with the flexible IP `ip_id`."""
        body: JSON = {
            "name": name,
            "commercial_type": offer.commercial_type,
            "image": offer.image,
            "project": self.project,
            "tags": list(tags),
            "dynamic_ip_required": ip_id is None,
            "routed_ip_enabled": True,
            "volumes": {
                "0": {
                    "boot": True,
                    "size": offer.root_gb * 10**9,
                    "volume_type": offer.volume_type,
                }
            },
        }
        if ip_id is not None:
            body["public_ips"] = [ip_id]
        path = f"instance/v1/zones/{offer.zone}/servers"
        return cast("JSON", self._call("POST", path, body=body)["server"])

    def set_user_data(self, zone: str, server_id: str, key: str, text: str) -> None:
        path = f"instance/v1/zones/{zone}/servers/{server_id}/user_data/{key}"
        self._call("PATCH", path, content=text.encode())

    def set_type(self, zone: str, server_id: str, commercial_type: str) -> None:
        """Change a stopped server's type; its volumes and IP stay."""
        path = f"instance/v1/zones/{zone}/servers/{server_id}"
        self._call("PATCH", path, body={"commercial_type": commercial_type})

    def set_tags(self, zone: str, server_id: str, tags: Sequence[str]) -> None:
        path = f"instance/v1/zones/{zone}/servers/{server_id}"
        self._call("PATCH", path, body={"tags": list(tags)})

    def action(self, zone: str, server_id: str, action: str) -> None:
        path = f"instance/v1/zones/{zone}/servers/{server_id}/action"
        self._call("POST", path, body={"action": action})

    def server(self, zone: str, server_id: str) -> JSON | None:
        try:
            found = self._call("GET", f"instance/v1/zones/{zone}/servers/{server_id}")
        except ScalewayError as err:
            if err.status == 404:
                return None
            raise
        return cast("JSON", found["server"])

    def delete_server(self, zone: str, server_id: str) -> None:
        self._call("DELETE", f"instance/v1/zones/{zone}/servers/{server_id}")

    def availability(self, zone: str) -> dict[str, str]:
        """Each commercial type's stock in a zone: "available", "scarce" or "shortage"."""
        stock: dict[str, str] = {}
        page = 1
        while True:  # 137 types in fr-par-2, 100 a page
            found = self._call(
                "GET", f"instance/v1/zones/{zone}/products/servers/availability",
                params={"per_page": STOCK_PER_PAGE, "page": page},
            )  # fmt: skip
            servers = cast("dict[str, JSON]", found.get("servers") or {})
            stock.update({k: str(info.get("availability", "")) for k, info in servers.items()})
            if len(servers) < STOCK_PER_PAGE:
                return stock
            page += 1

    def servers(self, zone: str) -> list[JSON]:
        params = {"project": self.project, "per_page": 50}
        return list(self._pages(f"instance/v1/zones/{zone}/servers", "servers", params))

    # --- IPs and volumes --------------------------------------------------------------------

    def create_ip(self, zone: str, tags: Sequence[str]) -> JSON:
        """Reserve a flexible IPv4: it keeps its address while its server is off."""
        body: JSON = {"project": self.project, "type": "routed_ipv4", "tags": list(tags)}
        return cast("JSON", self._call("POST", f"instance/v1/zones/{zone}/ips", body=body)["ip"])

    def ips(self, zone: str) -> list[JSON]:
        params = {"project": self.project, "per_page": 50}
        return list(self._pages(f"instance/v1/zones/{zone}/ips", "ips", params))

    def delete_ip(self, zone: str, ip_id: str) -> None:
        _gone_ok(lambda: self._call("DELETE", f"instance/v1/zones/{zone}/ips/{ip_id}"))

    def block_volumes(self, zone: str) -> list[JSON]:
        params = {"project_id": self.project, "page_size": 100}
        path = f"block/v1/zones/{zone}/volumes"
        return cast("list[JSON]", self._call("GET", path, params=params)["volumes"])

    def delete_block_volume(self, zone: str, volume_id: str) -> None:
        path = f"block/v1/zones/{zone}/volumes/{volume_id}"
        _gone_ok(lambda: self._call("DELETE", path))

    def create_block_volume(
        self, zone: str, name: str, gb: int, tags: Sequence[str], iops: int = 5000
    ) -> str:
        """A new empty Block Storage volume; returns its id once it is available."""
        body: JSON = {
            "name": name,
            "project_id": self.project,
            "from_empty": {"size": gb * 10**9},
            "perf_iops": iops,
            "tags": list(tags),
        }
        found = self._call("POST", f"block/v1/zones/{zone}/volumes", body=body)
        volume_id = str(found["id"])
        end = time.monotonic() + BOOT_TIMEOUT_S
        while time.monotonic() < end:
            state = self._call("GET", f"block/v1/zones/{zone}/volumes/{volume_id}").get("status")
            if state == "available":
                return volume_id
            time.sleep(POLL_S)
        msg = f"volume {volume_id} not available after {BOOT_TIMEOUT_S} s"
        raise TimeoutError(msg)

    def attach_block_volume(self, zone: str, server_id: str, volume_id: str) -> None:
        path = f"instance/v1/zones/{zone}/servers/{server_id}/attach-volume"
        self._call("POST", path, body={"volume_id": volume_id, "volume_type": "sbs_volume"})

    def instance_volumes(self, zone: str) -> list[JSON]:
        params = {"project": self.project, "per_page": 50}
        return list(self._pages(f"instance/v1/zones/{zone}/volumes", "volumes", params))

    def delete_instance_volume(self, zone: str, volume_id: str) -> None:
        path = f"instance/v1/zones/{zone}/volumes/{volume_id}"
        _gone_ok(lambda: self._call("DELETE", path))


def _gone_ok(call: Callable[[], object]) -> None:
    try:
        call()
    except ScalewayError as err:
        if err.status != 404:
            raise


# --- one machine, from creation to deletion ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class Machine:
    """A running GPU machine."""

    server_id: str
    name: str
    offer: Offer
    ip: str
    created: float
    """`time.time()` when it was created."""
    deadline: float
    """`time.time()` past which its worker deletes it."""


def key_tag(public_key: str) -> str:
    """The tag Scaleway's images read at every boot to write root's authorized_keys: a key
    given only through cloud-init is gone after the first reboot."""
    return f"AUTHORIZED_KEY={public_key.replace(' ', '_')}"


def cloud_init(public_key: str) -> str:
    """Lets the Mac in as root with this run's key, whatever the image's own key setup does."""
    return (
        "#cloud-config\n"
        "disable_root: false\n"
        "runcmd:\n"
        "  - mkdir -p /root/.ssh\n"
        f"  - echo '{public_key}' >> /root/.ssh/authorized_keys\n"
        "  - chmod 600 /root/.ssh/authorized_keys\n"
    )


@contextmanager
def gpu_machine(
    settings: Settings,
    api: InstanceApi,
    *,
    public_key: str,
    max_hours: float,
    offers: Sequence[Offer] = OFFERS,
    purpose: str = "",
    clock: Callable[[], float] = time.time,
) -> Generator[Machine]:
    """Start a GPU machine (first offer that has stock), yield it, delete it whatever happens."""
    ledger = MachineLedger(settings.scaleway_dir / "spend.jsonl")
    worst = max(o.eur_per_hour for o in offers) * max_hours
    name = f"{TAG}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    tags = [TAG, key_tag(public_key)]
    with ledger.hold(worst, settings.scw_budget_eur, name) as hold, _signals_raise():
        errors: list[str] = []
        for offer in offers:
            created = clock()
            try:
                server = api.create_server(offer, name, tags)
            except ScalewayError as err:
                errors.append(f"{offer.zone} {offer.commercial_type}: {err}")
                if out_of_stock(err):
                    logger.warning("%s %s: out of stock", offer.zone, offer.commercial_type)
                    continue
                raise
            server_id = str(server["id"])
            ledger.started(hold, server_id, offer, created, created + max_hours * 3600)
            logger.info("%s: created %s in %s", name, offer.commercial_type, offer.zone)
            try:
                api.set_user_data(offer.zone, server_id, "cloud-init", cloud_init(public_key))
                try:
                    api.action(offer.zone, server_id, "poweron")
                except ScalewayError as err:
                    if not out_of_stock(err):
                        raise
                    errors.append(f"{offer.zone} {offer.commercial_type}: {err}")
                    logger.warning(
                        "%s %s: out of stock at power on", offer.zone, offer.commercial_type
                    )
                    continue
                ip = _wait_running(api, offer.zone, server_id)
                machine = Machine(server_id, name, offer, ip, created, created + max_hours * 3600)
                logger.info("%s: running at %s", name, ip)
                yield machine
                return
            finally:
                try:
                    delete_machine(api, offer.zone, server_id)
                except BaseException:
                    hold.kept = True  # it may still bill: `settle_holds` ends the hold
                    raise
                finally:
                    ledger.record(name, offer, clock() - created, purpose)
        msg = "no GPU machine could start:\n" + "\n".join(errors)
        raise NoMachineError(msg)


def _wait_running(api: InstanceApi, zone: str, server_id: str) -> str:
    end = time.monotonic() + BOOT_TIMEOUT_S
    while time.monotonic() < end:
        server = api.server(zone, server_id)
        if server is None:
            msg = f"server {server_id} vanished while starting"
            raise RuntimeError(msg)
        ips = cast("list[JSON]", server.get("public_ips") or [])
        v4 = [str(i["address"]) for i in ips if i.get("family") == "inet"]
        if server.get("state") == "running" and v4:
            return v4[0]
        time.sleep(POLL_S)
    msg = f"server {server_id} not running after {BOOT_TIMEOUT_S} s"
    raise TimeoutError(msg)


def delete_machine(api: InstanceApi, zone: str, server_id: str) -> None:
    """Delete a server with its volumes and IPs, and wait until it is gone. Never skipped:
    on failure it logs what is left and raises, so `miroir scw ps` shows it."""
    server = api.server(zone, server_id)
    if server is None:
        return
    volumes = [
        (str(v["id"]), str(v.get("volume_type", "")))
        for v in cast("dict[str, JSON]", server.get("volumes") or {}).values()
    ]
    ips = [str(i["id"]) for i in cast("list[JSON]", server.get("public_ips") or [])]
    end = time.monotonic() + DELETE_TIMEOUT_S
    while server is not None and time.monotonic() < end:
        state = server.get("state")
        try:
            if state == "running":
                api.action(zone, server_id, "terminate")
            elif state == "stopped":
                api.delete_server(zone, server_id)
        except ScalewayError as err:
            logger.warning("deleting %s (%s): %s; trying again", server_id, state, err)
        time.sleep(POLL_S)
        server = api.server(zone, server_id)
    if server is not None:
        msg = (
            f"server {server_id} in {zone} still there after {DELETE_TIMEOUT_S} s: "
            "run `miroir scw cleanup`"
        )
        raise RuntimeError(msg)
    for volume_id, kind in volumes:
        _retry(lambda v=volume_id, k=kind: _delete_volume(api, zone, v, k))
    for ip_id in ips:
        _retry(lambda i=ip_id: api.delete_ip(zone, i))
    logger.info(
        "deleted server %s with %d volume(s) and %d IP(s)", server_id, len(volumes), len(ips)
    )


def _delete_volume(api: InstanceApi, zone: str, volume_id: str, kind: str) -> None:
    if kind == "sbs_volume":
        api.delete_block_volume(zone, volume_id)
    else:
        api.delete_instance_volume(zone, volume_id)


def _retry(call: Callable[[], None], attempts: int = 12) -> None:
    """Volumes stay "in use" for a little while after their server goes."""
    for attempt in range(attempts):
        try:
            call()
            return
        except ScalewayError as err:
            if attempt == attempts - 1:
                raise
            logger.info("not yet: %s", err)
            time.sleep(POLL_S)


@contextmanager
def _signals_raise() -> Generator[None]:
    """SIGTERM and SIGHUP raise KeyboardInterrupt, as Ctrl-C does, so cleanup runs."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum: int, _frame: FrameType | None) -> None:
        raise KeyboardInterrupt(signal.Signals(signum).name)

    before = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


# --- what is left behind ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Leftover:
    zone: str
    kind: str
    """"server", "demo" or "wake" (machines kept), "volume", "instance-volume" or "ip"."""
    id: str
    label: str


def leftovers(api: InstanceApi, zones: Sequence[str] = ZONES) -> list[Leftover]:
    """Servers tagged `miroir`, and volumes and IPs attached to no server, in these zones."""
    found: list[Leftover] = []
    for zone in zones:
        for server in api.servers(zone):
            tags = cast("list[str]", server.get("tags") or [])
            if TAG in tags:
                label = (
                    f"{server.get('name')} {server.get('commercial_type')} {server.get('state')}"
                )
                kind = "demo" if DEMO_TAG in tags else "wake" if WAKE_TAG in tags else "server"
                found.append(Leftover(zone, kind, str(server["id"]), label))
        for volume in api.block_volumes(zone):
            if not volume.get("references"):
                size = cast("int", volume.get("size", 0)) // 10**9
                label = f"block {volume.get('name')} {size} GB"
                found.append(Leftover(zone, "volume", str(volume["id"]), label))
        for volume in api.instance_volumes(zone):
            if not volume.get("server"):
                label = f"{volume.get('volume_type')} {volume.get('name')}"
                found.append(Leftover(zone, "instance-volume", str(volume["id"]), label))
        for ip in api.ips(zone):
            if not ip.get("server"):
                found.append(Leftover(zone, "ip", str(ip["id"]), str(ip.get("address"))))
    return found


def delete_leftovers(api: InstanceApi, found: Sequence[Leftover]) -> None:
    """Servers first (with their volumes and IPs), then what is still loose. The demo and
    wake machines are never deleted here (`miroir demo destroy` does the first)."""
    for item in found:
        if item.kind == "server":
            delete_machine(api, item.zone, item.id)
    for item in found:
        if item.kind == "volume":
            _retry(lambda i=item: api.delete_block_volume(i.zone, i.id))
        elif item.kind == "instance-volume":
            _retry(lambda i=item: api.delete_instance_volume(i.zone, i.id))
        elif item.kind == "ip":
            api.delete_ip(item.zone, item.id)


# --- money ------------------------------------------------------------------------------------


class MachineHold:
    """One machine's longest life, held against the cap."""

    def __init__(self, hold_id: str, machine: str) -> None:
        self.id = hold_id
        self.machine = machine
        self.kept = False
        """The machine could not be deleted: leave the hold open when its block ends."""


class MachineLedger:
    """One JSON line per machine: its life and what it cost, rounded up to the minute.

    While a machine lives, a hold line keeps its longest life counted (`hold`), under a lock
    every process on the Mac shares, so two runs started together cannot both pass the cap.
    A hold names its machine, and stays counted until a line ends it: a killed process, or a
    delete that failed, leaves the machine's money held until `settle_holds` finds it gone
    and writes what it cost. Holds that name no machine, from before this rule, end with
    their process.
    """

    def __init__(self, path: Path, *, alive: Callable[[int], bool] | None = None) -> None:
        self._path = path
        self._alive = alive or _alive

    def record(self, name: str, offer: Offer, seconds: float, purpose: str) -> float:
        minutes = max(1, math.ceil(seconds / 60))
        cost = minutes * 60 * offer.eur_per_s
        return self.record_cost(
            name, offer.zone, offer.commercial_type, minutes=minutes, cost=cost, purpose=purpose
        )

    def record_cost(
        self, name: str, zone: str, kind: str, *, minutes: int, cost: float, purpose: str
    ) -> float:
        """One line of any kind: a machine's life, or storage kept between demos."""
        line = {
            "at": datetime.now(UTC).isoformat(),
            "name": name,
            "zone": zone,
            "type": kind,
            "minutes": minutes,
            "cost_eur": round(cost, 4),
            "purpose": purpose,
        }
        with locked(self._path):
            append_lines(self._path, [json.dumps(line).encode()])
        logger.info("%s: %d min of %s, €%.3f", name, minutes, kind, cost)
        return cost

    def names(self) -> set[str]:
        """The name of every line that holds a cost."""
        return {str(line["name"]) for line in self._lines() if "name" in line}

    def total_eur(self) -> float:
        return sum(float(cast("float", line.get("cost_eur", 0.0))) for line in self._lines())

    def held_eur(self) -> float:
        """The longest lives of machines not known to be gone."""
        lines = self._lines()
        released = {line.get("release") for line in lines}
        return sum(
            float(cast("float", line["hold_eur"]))
            for line in lines
            if "hold_eur" in line
            and line.get("hold") not in released
            and ("machine" in line or self._alive(int(cast("int", line.get("pid", 0)))))
        )

    def open_hold(self, worst_eur: float, cap_eur: float, machine: str) -> MachineHold:
        """Count `worst_eur` for `machine` from now on; refuse it past the cap."""
        held = MachineHold(uuid.uuid4().hex, machine)
        with locked(self._path):
            spent = self.total_eur() + self.held_eur()
            if spent + worst_eur > cap_eur:
                msg = (
                    f"a machine may cost up to €{worst_eur:.2f} and €{spent:.2f} is spent or held "
                    f"by machines alive now; together that passes the €{cap_eur:.2f} Scaleway cap"
                )
                raise RuntimeError(msg)
            line = {
                "hold": held.id,
                "hold_eur": round(worst_eur, 4),
                "pid": os.getpid(),
                "machine": machine,
            }
            append_lines(self._path, [json.dumps(line).encode()])
        return held

    def started(
        self, hold: MachineHold, server_id: str, offer: Offer, created: float, deadline: float
    ) -> None:
        """Say which server a hold covers, as soon as it exists."""
        line = {
            "started": hold.id,
            "server_id": server_id,
            "zone": offer.zone,
            "type": offer.commercial_type,
            "eur_per_hour": offer.eur_per_hour,
            "created": created,
            "deadline": deadline,
        }
        with locked(self._path):
            append_lines(self._path, [json.dumps(line).encode()])

    def release(self, hold_id: str) -> None:
        with locked(self._path):
            append_lines(self._path, [json.dumps({"release": hold_id}).encode()])

    @contextmanager
    def hold(
        self, worst_eur: float, cap_eur: float, machine: str = "machine"
    ) -> Generator[MachineHold]:
        """`open_hold` for a block: released when it ends, unless the block marks it kept."""
        held = self.open_hold(worst_eur, cap_eur, machine)
        try:
            yield held
        finally:
            if not held.kept:
                self.release(held.id)

    def open_machine_holds(self) -> list[OpenHold]:
        """Holds naming a machine, whose process is gone, and that no line has ended."""
        lines = self._lines()
        released = {line.get("release") for line in lines}
        starts = {line["started"]: line for line in lines if "started" in line}
        return [
            OpenHold(str(line["hold"]), str(line["machine"]), starts.get(line["hold"]))
            for line in lines
            if "hold_eur" in line
            and "machine" in line
            and line.get("hold") not in released
            and not self._alive(int(cast("int", line.get("pid", 0))))
        ]

    def cost_of(self, name: str) -> float:
        """What the ledger already says this machine cost."""
        return sum(
            float(cast("float", line.get("cost_eur", 0.0)))
            for line in self._lines()
            if line.get("name") == name
        )

    def _lines(self) -> list[JSON]:
        return [cast("JSON", json.loads(line)) for line in read_lines(self._path)]


@dataclass(frozen=True, slots=True)
class OpenHold:
    id: str
    machine: str
    start: JSON | None
    """The line saying which server it covers; None when none was made."""


def settle_holds(
    api: InstanceApi, ledger: MachineLedger, clock: Callable[[], float] = time.time
) -> list[str]:
    """End the holds whose run is dead and whose machine is gone, writing what each cost. Its
    end is unknown, so it is billed up to now, or up to its deadline. Returns their names."""
    settled: list[str] = []
    for hold in ledger.open_machine_holds():
        start = hold.start
        if start is None:
            ledger.release(hold.id)
            settled.append(hold.machine)
            continue
        zone, server_id = str(start["zone"]), str(start["server_id"])
        if api.server(zone, server_id) is not None:
            logger.warning("%s still exists: `miroir scw cleanup` deletes it", hold.machine)
            continue
        created = float(cast("float", start["created"]))
        end = min(clock(), float(cast("float", start["deadline"])))
        minutes = max(1, math.ceil((end - created) / 60))
        owed = minutes / 60 * float(cast("float", start["eur_per_hour"]))
        missing = max(owed - ledger.cost_of(hold.machine), 0.0)
        purpose = "settled after a killed run or failed delete"
        ledger.record_cost(
            hold.machine, zone, str(start["type"]), minutes=minutes, cost=missing, purpose=purpose
        )
        ledger.release(hold.id)
        settled.append(hold.machine)
    return settled


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
